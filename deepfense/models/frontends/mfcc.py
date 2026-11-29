import torchaudio

from deepfense.models.base_model import BaseFrontend
from deepfense.utils.registry import register_frontend


@register_frontend("mfcc")
class MFCCFrontend(BaseFrontend):
    """Convert mono waveforms to frame-wise MFCC features."""

    def __init__(self, config):
        super().__init__(config)
        sample_rate = config.get("sample_rate", 16000)
        n_mfcc = config.get("n_mfcc", 64)
        n_fft = config.get("n_fft", 512)
        hop_length = config.get("hop_length", 160)
        n_mels = config.get("n_mels", 80)

        if sample_rate <= 0 or n_mfcc <= 0 or n_fft <= 0 or hop_length <= 0 or n_mels <= 0:
            raise ValueError("MFCC parameters must be positive.")
        if n_mfcc > n_mels:
            raise ValueError("n_mfcc must not exceed n_mels.")

        self.n_mfcc = n_mfcc
        self.transform = torchaudio.transforms.MFCC(
            sample_rate=sample_rate,
            n_mfcc=n_mfcc,
            log_mels=True,
            melkwargs={
                "n_fft": n_fft,
                "hop_length": hop_length,
                "n_mels": n_mels,
            },
        )

    @property
    def output_dim(self):
        return self.n_mfcc

    def forward(self, input_data, mask=None):
        del mask
        if input_data.ndim != 2:
            raise ValueError(
                "MFCCFrontend expects mono waveforms with shape [Batch, Time]; "
                f"received shape {tuple(input_data.shape)}."
            )
        return self.transform(input_data).transpose(1, 2)
