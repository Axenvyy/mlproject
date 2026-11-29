import torch
import torchaudio
from deepfense.models.base_model import BaseFrontend
from deepfense.utils.registry import register_frontend


@register_frontend("clap")
class ClapWrapper(BaseFrontend):
    """Extract frozen, pooled audio embeddings using the Hugging Face CLAP model."""

    def __init__(self, config):
        super().__init__(config)

        self.ckpt_path = config.get("ckpt_path", "laion/clap-htsat-unfused")
        self.input_sample_rate = config.get("input_sample_rate", 16000)
        self.freeze = config.get("freeze", True)

        if self.input_sample_rate <= 0:
            raise ValueError("input_sample_rate must be positive.")
        if not self.freeze:
            raise ValueError(
                "The CLAP frontend uses non-differentiable audio feature extraction "
                "and currently requires freeze: true."
            )

        from transformers import ClapModel
        from transformers.models.clap.feature_extraction_clap import (
            ClapFeatureExtractor,
        )

        self.model = ClapModel.from_pretrained(self.ckpt_path)
        self.feature_extractor = ClapFeatureExtractor.from_pretrained(
            self.ckpt_path,
            truncation="rand_trunc",
            padding="repeatpad",
        )
        for parameter in self.model.parameters():
            parameter.requires_grad = False

    def forward(self, input_data, mask=None):
        del mask
        if input_data.ndim != 2:
            raise ValueError(
                "ClapWrapper expects mono waveforms with shape [Batch, Time]; "
                f"received shape {tuple(input_data.shape)}."
            )

        waveforms = input_data.detach().to(device="cpu", dtype=torch.float32)
        if self.input_sample_rate != self.feature_extractor.sampling_rate:
            waveforms = torchaudio.functional.resample(
                waveforms,
                orig_freq=self.input_sample_rate,
                new_freq=self.feature_extractor.sampling_rate,
            )

        audio_batch = [waveform.numpy() for waveform in waveforms.contiguous()]
        features = self.feature_extractor(
            audio_batch,
            sampling_rate=self.feature_extractor.sampling_rate,
            truncation="rand_trunc",
            padding="repeatpad",
            return_tensors="pt",
        )

        model_device = next(self.model.parameters()).device
        input_features = features["input_features"].to(model_device)
        is_longer = features.get("is_longer")
        if is_longer is not None:
            is_longer = is_longer.to(model_device)

        self.model.eval()
        with torch.no_grad():
            embeddings = self.model.get_audio_features(
                input_features=input_features,
                is_longer=is_longer,
            )

        if embeddings.ndim != 2 or embeddings.shape[0] != input_data.shape[0]:
            raise RuntimeError(
                "CLAP must return one embedding vector per input waveform; "
                f"received shape {tuple(embeddings.shape)}."
            )

        return embeddings.unsqueeze(1)
