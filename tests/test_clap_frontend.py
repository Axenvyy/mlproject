import unittest
from unittest.mock import patch

import torch
from torch import nn

from deepfense.models.frontends.clap import ClapWrapper
from deepfense.utils.registry import build_detector


class FakeClapModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))
        self.is_longer = None

    def get_audio_features(self, input_features, **kwargs):
        self.is_longer = kwargs.get("is_longer")
        return self.weight.expand(input_features.shape[0], 512)


class FakeClapFeatureExtractor:
    sampling_rate = 48000

    def __init__(self):
        self.waveforms = None
        self.call_args = None

    def __call__(self, waveforms, **kwargs):
        self.waveforms = waveforms
        self.call_args = kwargs
        batch_size = len(waveforms)
        return {
            "input_features": torch.zeros(batch_size, 1, 1001, 64),
            "is_longer": torch.zeros(batch_size, 1, dtype=torch.bool),
        }


class ClapFrontendTests(unittest.TestCase):
    def test_extracts_one_frozen_embedding_per_resampled_waveform(self):
        model = FakeClapModel()
        extractor = FakeClapFeatureExtractor()
        with (
            patch("transformers.ClapModel.from_pretrained", return_value=model),
            patch(
                "transformers.models.clap.feature_extraction_clap."
                "ClapFeatureExtractor.from_pretrained",
                return_value=extractor,
            ),
        ):
            frontend = ClapWrapper(
                {"ckpt_path": "test/model", "input_sample_rate": 16000}
            )
            result = frontend(torch.zeros(2, 16000))

        self.assertEqual(tuple(result.shape), (2, 1, 512))
        self.assertEqual(len(extractor.waveforms), 2)
        self.assertEqual(extractor.waveforms[0].shape[0], 48000)
        self.assertEqual(extractor.call_args["sampling_rate"], 48000)
        self.assertEqual(extractor.call_args["truncation"], "rand_trunc")
        self.assertEqual(extractor.call_args["padding"], "repeatpad")
        self.assertFalse(model.is_longer[0, 0].item())
        self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
        self.assertFalse(result.requires_grad)

    def test_rejects_unfrozen_configuration(self):
        with self.assertRaisesRegex(ValueError, "requires freeze: true"):
            ClapWrapper({"freeze": False})

    def test_rejects_non_mono_batch_shape(self):
        model = FakeClapModel()
        extractor = FakeClapFeatureExtractor()
        with (
            patch("transformers.ClapModel.from_pretrained", return_value=model),
            patch(
                "transformers.models.clap.feature_extraction_clap."
                "ClapFeatureExtractor.from_pretrained",
                return_value=extractor,
            ),
        ):
            frontend = ClapWrapper({"input_sample_rate": 48000})

        with self.assertRaisesRegex(ValueError, r"\[Batch, Time\]"):
            frontend(torch.zeros(2, 1, 16000))

    def test_clap_embeddings_flow_through_trainable_detector_head(self):
        model = FakeClapModel()
        extractor = FakeClapFeatureExtractor()
        detector_config = {
            "frontend": {
                "type": "clap",
                "args": {"input_sample_rate": 48000, "freeze": True},
            },
            "backend": {
                "type": "MLP",
                "args": {
                    "input_dim": 512,
                    "projection": [256],
                    "norm_type": "layer",
                    "pool": "mean",
                },
            },
            "loss": [
                {
                    "type": "CrossEntropy",
                    "embedding_dim": 256,
                    "n_classes": 2,
                }
            ],
        }
        with (
            patch("transformers.ClapModel.from_pretrained", return_value=model),
            patch(
                "transformers.models.clap.feature_extraction_clap."
                "ClapFeatureExtractor.from_pretrained",
                return_value=extractor,
            ),
        ):
            detector = build_detector("StandardDetector", detector_config)

        outputs = detector(torch.zeros(2, 16000))
        loss = detector.compute_loss(outputs, torch.tensor([0, 1]))
        loss.backward()

        self.assertEqual(tuple(outputs["embeddings"].shape), (2, 256))
        self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
