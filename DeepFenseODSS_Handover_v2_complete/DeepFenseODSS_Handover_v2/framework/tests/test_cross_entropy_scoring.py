import csv
import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch
from torch import nn

from deepfense.models.detector import ModularDetector
from deepfense.models.losses.cross_entropy import CrossEntropy
from deepfense.training.standard_trainer import StandardTrainer
from deepfense.training.evaluations.compute_eer import compute_eer
from deepfense.training.evaluations.metrics import compute_accuracy, compute_f1
from deepfense.cli.commands.test import run_evaluation as cli_evaluation
from deepfense.data.multicrop import validate_multicrop_model
from test import (
    MultiCropDataset,
    aggregate_crop_logits,
    build_multicrop_loader,
    multicrop_collate,
    run_evaluation as standalone_evaluation,
)


class FixedDetector(nn.Module):
    main_loss_type = "CrossEntropy"

    def forward(self, x, mask=None):
        return {"logits": x, "scores": x[:, 1] - x[:, 0]}

    def compute_loss(self, outputs, labels):
        return nn.functional.cross_entropy(outputs["logits"], labels)


class CrossEntropyScoringTests(unittest.TestCase):
    def test_binary_score_is_logit_difference_and_matches_argmax(self):
        loss = CrossEntropy({"embedding_dim": 2, "n_classes": 2})
        with torch.no_grad():
            loss.fc.weight.copy_(torch.eye(2))
            loss.fc.bias.zero_()
        logits = torch.tensor([[3.0, 1.0], [-4.0, -3.0], [1.0, 2.0]])
        scores = loss.get_score(logits).detach()
        torch.testing.assert_close(scores, torch.tensor([-2.0, 1.0, 1.0]))
        labels = np.array([0, 1, 0])
        self.assertEqual(compute_accuracy(labels, scores.numpy(), {})["ACC"],
                         compute_accuracy(labels, logits.numpy(), {})["ACC"])
        self.assertEqual(compute_f1(labels, scores.numpy(), {})["F1_SCORE"],
                         compute_f1(labels, logits.numpy(), {})["F1_SCORE"])

    def test_reverse_labels_and_multiclass_scores(self):
        binary = CrossEntropy({"embedding_dim": 2, "n_classes": 2, "bonafide_label": 0})
        with torch.no_grad():
            binary.fc.weight.copy_(torch.eye(2))
            binary.fc.bias.zero_()
        torch.testing.assert_close(binary.get_score(torch.tensor([[3.0, 1.0]])), torch.tensor([2.0]))
        multiclass = CrossEntropy({"embedding_dim": 2, "n_classes": 3})
        inputs = torch.randn(4, 2)
        torch.testing.assert_close(multiclass.get_score(inputs), multiclass.get_logits(inputs))

    def test_logit_difference_corrects_ranking(self):
        labels = np.array([0, 1])
        logits = torch.tensor([[3.0, 1.0], [0.0, 0.5]])
        loss = CrossEntropy({"embedding_dim": 2, "n_classes": 2})
        with torch.no_grad():
            loss.fc.weight.copy_(torch.eye(2))
            loss.fc.bias.zero_()
            scores = loss.get_score(logits).numpy()
        self.assertEqual(compute_eer(labels, logits[:, 1].numpy(), {})["EER"], 1.0)
        self.assertEqual(compute_eer(labels, scores, {})["EER"], 0.0)

    def test_detector_binary_probability_matches_softmax(self):
        class IdentityFrontend(nn.Module):
            def forward(self, x, mask=None):
                return x

        model = ModularDetector.__new__(ModularDetector)
        nn.Module.__init__(model)
        model.frontend = IdentityFrontend()
        model.backend = nn.Identity()
        model.main_loss_idx = 0
        model.losses = nn.ModuleList([CrossEntropy({"embedding_dim": 2, "n_classes": 2})])
        outputs = model(torch.tensor([[3.0, 1.0], [-4.0, -3.0]]))
        torch.testing.assert_close(outputs["probs"], outputs["logits"].softmax(dim=-1)[:, 1])

    def test_both_evaluation_entrypoints_export_actual_class_logits(self):
        batch = {
            "x": torch.tensor([[3.0, 1.0], [-4.0, -3.0]]),
            "label": torch.tensor([0, 1]),
            "dataset_name": ["ODSS", "ODSS"],
            "ID": ["a", "b"],
        }
        for evaluate in (standalone_evaluation, cli_evaluation):
            with self.subTest(evaluate=evaluate), tempfile.TemporaryDirectory() as tmp:
                evaluate(FixedDetector(), [batch], None, "cpu", logging.getLogger(__name__), tmp)
                path = Path(tmp) / "results" / "predictions" / "ODSS_predictions.txt"
                with path.open(newline="") as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual(float(rows[0]["score_class0"]), 3.0)
                self.assertEqual(float(rows[0]["score_class1"]), 1.0)
                self.assertEqual(float(rows[1]["score_class0"]), -4.0)
                self.assertEqual(float(rows[1]["score_class1"]), -3.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for device regression")
    def test_standalone_and_training_validation_move_masks_to_gpu(self):
        class MaskCheckingDetector(FixedDetector):
            def forward(self, x, mask=None):
                if mask is None or mask.device != x.device:
                    raise ValueError("Mask must be on the input device")
                return super().forward(x, mask=mask)

        model = MaskCheckingDetector().to("cuda")
        batch = {
            "x": torch.tensor([[3.0, 1.0], [-4.0, -3.0]]),
            "mask": torch.ones(2, 2),
            "label": torch.tensor([0, 1]),
            "dataset_name": ["ODSS", "ODSS"],
            "ID": ["a", "b"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            standalone_evaluation(model, [batch], None, "cuda", logging.getLogger(__name__), tmp)

        trainer = StandardTrainer.__new__(StandardTrainer)
        trainer.model, trainer.val_loader, trainer.device, trainer.ddp = model, [batch], "cuda", False
        trainer.use_steps_for_viz, trainer.wandb = False, None
        trainer._compute_metrics = Mock(return_value={})
        trainer._update_history = Mock()
        trainer._plot_metric_trends = Mock()
        trainer._log_results = Mock()
        trainer.evaluate(1, 0)

    def test_multicrop_averages_only_long_audio_logits(self):
        samples = [
            {"x": torch.tensor([1.0, 2.0, 3.0]), "label": torch.tensor(0),
             "dataset_name": "ODSS", "ID": "short"},
            {"x": torch.arange(8, dtype=torch.float32), "label": torch.tensor(1),
             "dataset_name": "ODSS", "ID": "long"},
            {"x": torch.arange(10, 18, dtype=torch.float32), "label": torch.tensor(0),
             "dataset_name": "ODSS", "ID": "other"},
        ]
        dataset = MultiCropDataset(samples, 4)
        batch = multicrop_collate([dataset[0], dataset[1], dataset[2]])
        torch.testing.assert_close(batch["x"], torch.tensor([[1., 2., 3., 1.], [0., 1., 2., 3.], [10., 11., 12., 13.]]))
        torch.testing.assert_close(batch["extra_crops"], torch.tensor([
            [2., 3., 4., 5.], [4., 5., 6., 7.], [12., 13., 14., 15.], [14., 15., 16., 17.],
        ]))
        self.assertEqual(batch["crop_owner"].tolist(), [1, 1, 2, 2])

        class CropDetector(nn.Module):
            def forward(self, x, mask=None):
                logits = torch.stack((x[:, 0], x[:, -1]), dim=1)
                return {"logits": logits, "scores": logits[:, 1] - logits[:, 0]}

        model = CropDetector()
        original = model(batch["x"])
        combined = aggregate_crop_logits(model, original, batch, "cpu")
        torch.testing.assert_close(combined["logits"], torch.tensor([[1., 1.], [2., 5.], [12., 15.]]))
        torch.testing.assert_close(combined["scores"], torch.tensor([0., 3., 3.]))
        torch.testing.assert_close(combined["probs"], combined["logits"].softmax(dim=-1)[:, 1])
        torch.testing.assert_close(original["logits"], torch.tensor([[1., 1.], [0., 3.], [10., 13.]]))

    def test_multicrop_rejects_models_without_a_compatible_loss(self):
        model = nn.Module()
        model.main_loss_type = "CrossEntropy"
        with self.assertRaisesRegex(ValueError, "binary CrossEntropy"):
            validate_multicrop_model(model)

    def test_multicrop_rejects_incompatible_preprocessing(self):
        config = {"dataset_type": "StandardDataset", "shuffle": True,
                  "base_transform": [{"type": "pad", "max_len": 4}]}
        with self.assertRaisesRegex(ValueError, "unshuffled"):
            build_multicrop_loader(config)
        config["shuffle"] = False
        config["base_transform"][0]["random_pad"] = True
        with self.assertRaisesRegex(ValueError, "deterministic"):
            build_multicrop_loader(config)


if __name__ == "__main__":
    unittest.main()
