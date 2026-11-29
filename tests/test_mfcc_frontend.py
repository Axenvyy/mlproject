import unittest

import torch
import torchaudio

from deepfense.models.frontends.mfcc import MFCCFrontend
from deepfense.utils.registry import build_detector, build_frontend


class MFCCFrontendTests(unittest.TestCase):
    def test_features_match_torchaudio_and_are_independent_across_batch(self):
        torch.manual_seed(42)
        waveforms = torch.randn(2, 4000)
        frontend = build_frontend("mfcc", {})
        features = frontend(waveforms)
        expected = torchaudio.transforms.MFCC(
            sample_rate=16000,
            n_mfcc=64,
            log_mels=True,
            melkwargs={"n_fft": 512, "hop_length": 160, "n_mels": 80},
        )(waveforms).transpose(1, 2)

        self.assertEqual(tuple(features.shape), (2, 26, 64))
        self.assertEqual(frontend.output_dim, 64)
        torch.testing.assert_close(features, expected)
        torch.testing.assert_close(features[0], frontend(waveforms[:1])[0])

        custom = build_frontend("mfcc", {"n_mfcc": 20, "n_mels": 40})
        self.assertEqual(custom.output_dim, 20)
        self.assertEqual(custom(waveforms).shape[-1], 20)

    def test_rejects_invalid_input_and_parameters(self):
        with self.assertRaisesRegex(ValueError, "must not exceed"):
            MFCCFrontend({"n_mfcc": 81, "n_mels": 80})
        with self.assertRaisesRegex(ValueError, "must be positive"):
            MFCCFrontend({"hop_length": 0})
        with self.assertRaisesRegex(ValueError, r"\[Batch, Time\]"):
            MFCCFrontend({})(torch.zeros(2, 1, 4000))

    def test_mfcc_nes2net_detector_trains(self):
        detector = build_detector(
            "StandardDetector",
            {
                "frontend": {"type": "mfcc"},
                "backend": {"type": "Nes2Net", "args": {"input_dim": 64, "pool": "mean"}},
                "loss": [{"type": "CrossEntropy", "embedding_dim": 64, "n_classes": 2}],
            },
        )
        outputs = detector(torch.randn(2, 4000))
        loss = detector.compute_loss(outputs, torch.tensor([0, 1]))
        loss.backward()

        self.assertEqual(tuple(outputs["embeddings"].shape), (2, 64))
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(any(p.grad is not None for p in detector.backend.parameters()))


if __name__ == "__main__":
    unittest.main()
