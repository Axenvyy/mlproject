import numpy as np

from deepfense.utils.registry import register_transform


@register_transform("audiomentations")
class AudiomentationsTransform:
    """Apply selected length-preserving audiomentations transforms to a waveform."""

    def __init__(
        self,
        transforms: list[dict],
        sample_rate: int = 16000,
        p: float = 1.0,
    ):
        try:
            from audiomentations import AddGaussianNoise, Compose, Gain
        except ImportError as exc:
            raise ImportError(
                "The audiomentations transform requires the optional dependency. "
                'Install it with: pip install -e ".[audio-augmentations]"'
            ) from exc

        if not transforms:
            raise ValueError("AudiomentationsTransform requires at least one transform.")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be between 0 and 1.")

        supported_transforms = {
            "AddGaussianNoise": AddGaussianNoise,
            "Gain": Gain,
        }
        loaded_transforms = []
        for transform_cfg in transforms:
            cfg = transform_cfg.copy()
            transform_type = cfg.pop("type", None)
            if transform_type not in supported_transforms:
                supported = ", ".join(sorted(supported_transforms))
                raise ValueError(
                    f"Unsupported audiomentations transform {transform_type!r}. "
                    f"Supported transforms: {supported}."
                )
            loaded_transforms.append(supported_transforms[transform_type](**cfg))

        self.sample_rate = sample_rate
        self.transform = Compose(loaded_transforms, p=p)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        samples = np.asarray(x, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError(
                f"AudiomentationsTransform expects mono audio with shape [Time]; "
                f"received shape {samples.shape}."
            )

        augmented = np.asarray(
            self.transform(samples=samples, sample_rate=self.sample_rate),
            dtype=np.float32,
        )
        if augmented.shape != samples.shape:
            raise ValueError(
                "Audiomentations transform changed the waveform length from "
                f"{samples.shape[0]} to {augmented.shape[0]} samples."
            )
        return augmented
