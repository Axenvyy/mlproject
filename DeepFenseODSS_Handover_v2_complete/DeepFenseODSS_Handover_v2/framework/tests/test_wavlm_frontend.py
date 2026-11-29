import unittest
from unittest.mock import patch

from torch import nn

from deepfense.models.frontends.wavlm import WavLMWrapper


class WavLMFrontendTests(unittest.TestCase):
    def test_huggingface_spec_augment_can_be_disabled_without_changing_default(self):
        config = {"source": "huggingface", "ckpt_path": "example", "freeze": True}
        with patch("transformers.WavLMModel.from_pretrained", return_value=nn.Linear(1, 1)) as load:
            WavLMWrapper(config)
            load.assert_called_once_with("example")
            load.reset_mock()
            WavLMWrapper({**config, "apply_spec_augment": False})
            load.assert_called_once_with("example", apply_spec_augment=False)


if __name__ == "__main__":
    unittest.main()
