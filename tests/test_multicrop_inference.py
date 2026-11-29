import contextlib
import importlib.util
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn


spec = importlib.util.spec_from_file_location(
    "simple_infer", Path(__file__).resolve().parents[1] / "simple.infer.py"
)
infer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(infer)


class FakeDetector(nn.Module):
    main_loss_type = "CrossEntropy"
    losses = [SimpleNamespace(num_classes=2, bonafide_label=1)]

    def forward(self, x, mask=None):
        logits = torch.stack((torch.zeros_like(x[:, 0]), x[:, 0]), dim=1)
        return {"logits": logits, "scores": logits[:, 1]}


class MultiCropInferenceTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "model": {"type": "StandardDetector", "loss": [{"type": "CrossEntropy"}]},
            "data": {
                "sampling_rate": 8000,
                "label_map": {"bonafide": 1, "spoof": 0},
                "val": {"dataset_type": "StandardDataset", "target_sr": 16000,
                        "base_transform": [{"type": "pad", "max_len": 4}]},
            },
        }

    def run_inference(self, options):
        args = ["simple.infer.py", "sample.wav", "--config", "config.yaml",
                "--checkpoint", "model.pth", "--device", "cpu", "--json"] + options
        out = io.StringIO()
        with patch.object(sys, "argv", args), \
             patch.object(infer, "load_config", return_value=self.config), \
             patch.object(infer, "load_audio", return_value=np.arange(8, dtype=np.float32)) as load_audio, \
             patch.object(torch, "load", return_value={"model_state": {}}), \
             patch.object(infer, "build_model", return_value=(FakeDetector(), "")), \
             contextlib.redirect_stdout(out):
            infer.main()
        return json.loads(out.getvalue())["results"][0], load_audio

    def test_multicrop_is_opt_in_and_averages_validation_crops(self):
        single, single_loader = self.run_inference([])
        multi, multi_loader = self.run_inference(["--multi-crop"])
        self.assertEqual(single["score"], 0.0)
        self.assertNotIn("crop_count", single)
        self.assertEqual(multi["score"], 2.0)
        self.assertEqual(multi["crop_count"], 3)
        self.assertEqual(multi["threshold"], 0.5)
        self.assertEqual(single_loader.call_args.kwargs["target_sr"], 8000)
        self.assertEqual(multi_loader.call_args.kwargs["target_sr"], 16000)

    def test_multicrop_rejects_different_window(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_inference(["--multi-crop", "--max-len", "8"])


if __name__ == "__main__":
    unittest.main()
