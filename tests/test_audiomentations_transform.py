import os
import pickle
import tempfile
import unittest

import numpy as np
import pandas as pd
import soundfile as sf

import deepfense.data
from deepfense.data.data_utils import build_dataloader
from deepfense.utils.registry import build_transforms_pipeline


class AudiomentationsTransformTests(unittest.TestCase):
    def make_transform(self, *, pipeline_probability=1.0):
        return build_transforms_pipeline(
            [
                {
                    "type": "audiomentations",
                    "sample_rate": 16000,
                    "p": pipeline_probability,
                    "transforms": [
                        {
                            "type": "AddGaussianNoise",
                            "min_amplitude": 0.1,
                            "max_amplitude": 0.1,
                            "p": 1.0,
                        }
                    ],
                }
            ]
        )

    def test_probability_zero_leaves_audio_unchanged(self):
        audio = np.linspace(-0.5, 0.5, 16000, dtype=np.float32)
        transform = self.make_transform(pipeline_probability=0.0)

        result = transform(audio)

        np.testing.assert_array_equal(result, audio)

    def test_augmentation_is_finite_and_preserves_shape(self):
        audio = np.zeros(16000, dtype=np.float32)
        transform = self.make_transform()

        result = transform(audio)

        self.assertEqual(result.shape, audio.shape)
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.isfinite(result).all())
        self.assertFalse(np.array_equal(result, audio))

    def test_transform_pipeline_can_be_pickled_for_spawn_workers(self):
        transform = self.make_transform()

        restored = pickle.loads(pickle.dumps(transform))

        self.assertEqual(restored.transforms[0].sample_rate, 16000)

    def test_dataset_loader_applies_augmentation_in_spawn_workers(self):
        with tempfile.TemporaryDirectory() as root:
            rows = []
            for index, label in enumerate(("bonafide", "spoof")):
                filename = f"sample_{index}.wav"
                audio = np.zeros(1600, dtype=np.float32)
                sf.write(os.path.join(root, filename), audio, 16000)
                rows.append({"path": filename, "label": label, "ID": str(index)})

            parquet_path = os.path.join(root, "samples.parquet")
            pd.DataFrame(rows).to_parquet(parquet_path)
            loader = build_dataloader(
                {
                    "dataset_type": "StandardDataset",
                    "dataset_names": ["test"],
                    "parquet_files": [parquet_path],
                    "root_dir": root,
                    "label_map": {"bonafide": 1, "spoof": 0},
                    "batch_size": 2,
                    "shuffle": False,
                    "num_workers": 2,
                    "base_transform": [
                        {
                            "type": "pad",
                            "max_len": 1600,
                            "random_pad": False,
                            "pad_type": "repeat",
                        }
                    ],
                    "augment_transform": [
                        {
                            "type": "audiomentations",
                            "sample_rate": 16000,
                            "transforms": [
                                {
                                    "type": "AddGaussianNoise",
                                    "min_amplitude": 0.01,
                                    "max_amplitude": 0.01,
                                    "p": 1.0,
                                }
                            ],
                        }
                    ],
                }
            )

            batches = list(loader)

        self.assertEqual(len(batches), 1)
        self.assertEqual(tuple(batches[0]["x"].shape), (2, 1600))
        self.assertEqual(batches[0]["label"].tolist(), [1, 0])
        self.assertTrue(np.isfinite(batches[0]["x"].numpy()).all())

    def test_unsupported_transform_fails_with_supported_names(self):
        with self.assertRaisesRegex(ValueError, "Supported transforms"):
            build_transforms_pipeline(
                [
                    {
                        "type": "audiomentations",
                        "transforms": [{"type": "TimeStretch"}],
                    }
                ]
            )


if __name__ == "__main__":
    unittest.main()
