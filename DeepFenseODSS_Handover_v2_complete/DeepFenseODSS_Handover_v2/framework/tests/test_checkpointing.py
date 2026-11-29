import logging
import os
import tempfile
import unittest
from types import SimpleNamespace

import torch
from torch import nn
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from deepfense.data.data_utils import EpochRandomSampler, ResumableSampler
from deepfense.training.standard_trainer import StandardTrainer
from deepfense.models.losses.cross_entropy import CrossEntropy


class ToyAudioDataset(Dataset):
    def __init__(self):
        self.seen = []

    def __len__(self):
        return 4

    def __getitem__(self, index):
        self.seen.append(index)
        return {
            "x": torch.tensor([float(index)]),
            "label": torch.tensor(index % 2),
        }


class ToyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(1, 2)

    def forward(self, inputs):
        return {"logits": self.classifier(inputs)}

    def compute_loss(self, outputs, labels):
        return nn.functional.cross_entropy(outputs["logits"], labels)


class BinaryCrossEntropyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.main_loss_type = "CrossEntropy"
        self.main_loss_idx = 0
        self.losses = nn.ModuleList([CrossEntropy({"embedding_dim": 2, "n_classes": 2})])


class CheckpointingTests(unittest.TestCase):
    def make_trainer(self, output_dir):
        trainer = StandardTrainer.__new__(StandardTrainer)
        trainer.model = nn.Linear(2, 2)
        trainer.ddp = False
        trainer.is_main = True
        trainer.optimizer = torch.optim.Adam(trainer.model.parameters())
        trainer.scheduler = None
        trainer.config = SimpleNamespace(output_dir=output_dir)
        trainer.ckpts_dir = os.path.join(output_dir, "ckpts")
        trainer.logger = logging.getLogger("test-checkpointing")
        trainer.best_metric = 0.1
        trainer.global_step = 0
        trainer.start_epoch = 0
        trainer.resume_batch_idx = 0
        trainer.device = "cpu"
        trainer.checkpoint_every_steps = 500
        trainer.latest_checkpoint_step = None
        os.makedirs(trainer.ckpts_dir, exist_ok=True)
        return trainer

    def make_training_config(self, output_dir, max_steps):
        return OmegaConf.create(
            {
                "device": "cpu",
                "output_dir": output_dir,
                "_ddp": False,
                "_rank": 0,
                "optimizer": {"type": "sgd", "lr": 0.01},
                "metrics": {},
                "epochs": 1,
                "eval_every_epochs": 2,
                "batch_log_interval": None,
                "gradient_accumulation_steps": 2,
                "checkpoint_every_steps": 1,
                "max_steps": max_steps,
            }
        )

    def test_resumable_sampler_replays_epoch_order_after_batch_offset(self):
        data = list(range(17))
        sampler = ResumableSampler(EpochRandomSampler(data, seed=11))
        sampler.set_epoch(3)
        expected = list(sampler)

        resumed_sampler = ResumableSampler(EpochRandomSampler(data, seed=11))
        resumed_sampler.set_epoch(3)
        resumed_sampler.set_start_index(8)

        self.assertEqual(list(resumed_sampler), expected[8:])
        self.assertEqual(len(resumed_sampler), len(expected) - 8)

    def test_latest_checkpoint_overwrites_and_resumes_at_next_batch(self):
        with tempfile.TemporaryDirectory() as root:
            output_dir = os.path.join(root, "source_run")
            resumed_dir = os.path.join(root, "resumed_run")
            trainer = self.make_trainer(output_dir)
            first_path = trainer.save_checkpoint(
                epoch=2, step=500, batch_idx=9, latest=True
            )
            latest_path = trainer.save_checkpoint(
                epoch=2, step=1000, batch_idx=19, latest=True
            )

            self.assertEqual(first_path, latest_path)
            self.assertTrue(latest_path.endswith(os.path.join("ckpts", "latest.pth")))
            self.assertEqual(os.listdir(trainer.ckpts_dir), ["latest.pth"])

            resumed = self.make_trainer(resumed_dir)
            resumed.load_checkpoint(latest_path)

            self.assertEqual(resumed.global_step, 1000)
            self.assertEqual(resumed.start_epoch, 1)
            self.assertEqual(resumed.resume_batch_idx, 20)
            resumed_latest = os.path.join(resumed_dir, "ckpts", "latest.pth")
            self.assertTrue(os.path.isfile(resumed_latest))
            self.assertEqual(torch.load(latest_path, map_location="cpu")["step"], 1000)
            for name, value in trainer.model.state_dict().items():
                torch.testing.assert_close(value, resumed.model.state_dict()[name])

    def test_best_checkpoint_keeps_existing_names_and_paths(self):
        with tempfile.TemporaryDirectory() as output_dir:
            trainer = self.make_trainer(output_dir)

            path = trainer.save_checkpoint(epoch=3, step=2500, is_best=True)

            self.assertTrue(
                path.endswith(
                    os.path.join("ckpts", "ckpt_epoch003_step002500.pth")
                )
            )
            self.assertTrue(os.path.isfile(os.path.join(output_dir, "best_model.pth")))

    def test_resume_learning_rate_override_is_saved_with_optimizer_state(self):
        with tempfile.TemporaryDirectory() as root:
            source = self.make_trainer(os.path.join(root, "source"))
            source.optimizer.param_groups[0]["lr"] = 0.00001
            path = source.save_checkpoint(epoch=4, step=12, latest=True)
            resumed = self.make_trainer(os.path.join(root, "resumed"))
            resumed.load_checkpoint(path, learning_rate=0.00003)
            self.assertEqual(resumed.optimizer.param_groups[0]["lr"], 0.00003)
            saved = torch.load(
                os.path.join(resumed.ckpts_dir, "latest.pth"), map_location="cpu"
            )
            self.assertEqual(saved["optimizer_state"]["param_groups"][0]["lr"], 0.00003)
            self.assertEqual(torch.load(path, map_location="cpu")["optimizer_state"]["param_groups"][0]["lr"], 0.00001)

    def test_resume_rejects_invalid_learning_rate_or_scheduler(self):
        with tempfile.TemporaryDirectory() as root:
            trainer = self.make_trainer(root)
            for rate in (0, -1, float("nan"), float("inf")):
                with self.subTest(rate=rate), self.assertRaisesRegex(ValueError, "finite and positive"):
                    trainer.load_checkpoint("unused", learning_rate=rate)
            trainer.scheduler = object()
            with self.assertRaisesRegex(ValueError, "scheduler"):
                trainer.load_checkpoint("unused", learning_rate=0.00003)

    def test_resume_resets_legacy_score_metric_but_preserves_new_metric(self):
        with tempfile.TemporaryDirectory() as root:
            source = self.make_trainer(os.path.join(root, "source"))
            source.model = BinaryCrossEntropyDetector()
            source.optimizer = torch.optim.Adam(source.model.parameters())
            source.config = OmegaConf.create({"output_dir": os.path.join(root, "source"),
                                               "monitor_metric": "EER", "monitor_mode": "min"})
            path = source.save_checkpoint(epoch=4, step=12, latest=True)
            state = torch.load(path, map_location="cpu")
            state.pop("score_version")
            legacy_path = os.path.join(root, "legacy.pth")
            torch.save(state, legacy_path)
            for filename, metric, expected in (
                (legacy_path, "EER", float("inf")),
                (path, "EER", 0.1),
                (legacy_path, "loss", 0.1),
            ):
                resumed = self.make_trainer(os.path.join(root, "resumed"))
                resumed.model = BinaryCrossEntropyDetector()
                resumed.optimizer = torch.optim.Adam(resumed.model.parameters())
                resumed.config = OmegaConf.create({"output_dir": os.path.join(root, "resumed"),
                                                    "monitor_metric": metric, "monitor_mode": "min"})
                resumed.load_checkpoint(filename)
                self.assertEqual(resumed.best_metric, expected)

    def test_training_saves_at_interval_and_resumes_remaining_batches(self):
        with tempfile.TemporaryDirectory() as output_dir:
            dataset = ToyAudioDataset()
            sampler = ResumableSampler(EpochRandomSampler(dataset, seed=19))
            first_loader = DataLoader(dataset, batch_size=1, sampler=sampler)
            first = StandardTrainer(
                ToyDetector(),
                first_loader,
                [],
                self.make_training_config(output_dir, max_steps=1),
            )
            first.train()

            checkpoint_path = os.path.join(output_dir, "ckpts", "latest.pth")
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            self.assertEqual(checkpoint["step"], 1)
            self.assertEqual(checkpoint["batch_idx"], 1)

            expected_order = list(
                ResumableSampler(EpochRandomSampler(dataset, seed=19))
            )
            resumed_sampler = ResumableSampler(
                EpochRandomSampler(dataset, seed=19)
            )
            second_loader = DataLoader(
                dataset, batch_size=1, sampler=resumed_sampler
            )
            resumed = StandardTrainer(
                ToyDetector(),
                second_loader,
                [],
                self.make_training_config(output_dir, max_steps=2),
            )
            resumed.load_checkpoint(checkpoint_path)
            resumed.train()

            self.assertEqual(dataset.seen, expected_order)
            self.assertEqual(resumed.global_step, 2)


if __name__ == "__main__":
    unittest.main()
