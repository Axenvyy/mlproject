"""Phase-aware MFCC-style frontend.

Computes a multi-channel time-frequency image per utterance:

  channel 0        log-mel spectrogram (magnitude), per-utterance CMVN
  channel 1        first temporal delta of channel 0
  channel 2        second temporal delta of channel 0
  channel 3        mel-band modified group delay (phase), optional

Channel 3 is the novel part: group delay is the negative derivative of the STFT
phase with respect to frequency,

    tau(omega) = -d phi / d omega = (Xr*Yr + Xi*Yi) / |X|^2

where Y is the STFT computed with the time-weighted window n*w[n].  A per-band
learnable gate multiplies the phase channel so the model can learn which mel
bands carry trustworthy phase information (phase is noisy in low-SNR bands).
The gate values are readable after training for interpretability.

Output shape: [B, C, n_mels, T] with C = 3 (no phase) or 4 (phase).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from deepfense.models.base_model import BaseFrontend
from deepfense.utils.registry import register_frontend


@register_frontend("phase_mfcc")
class PhaseMFCCFrontend(BaseFrontend):
    """Log-mel + deltas (+ gated mel-band group delay) frontend."""

    def __init__(self, config):
        super().__init__(config)

        sample_rate = int(config.get("sample_rate", 16000))
        n_fft = int(config.get("n_fft", 512))
        win_length = int(config.get("win_length", 400))
        hop_length = int(config.get("hop_length", 160))
        n_mels = int(config.get("n_mels", 64))
        f_min = float(config.get("f_min", 0.0))
        f_max = float(config.get("f_max", sample_rate / 2.0))

        self.use_phase = bool(config.get("use_phase", True))
        self.use_deltas = bool(config.get("use_deltas", True))
        self.center = bool(config.get("center", True))
        self.mgd_gamma = float(config.get("mgd_gamma", 0.5))
        self.eps = float(config.get("eps", 1e-6))
        # Group delay is expressed in samples; divide by this before tanh so the
        # feature sits in a roughly [-1, 1] range for typical speech.
        self.phase_scale = float(config.get("phase_scale", n_fft / 8.0))
        self.gate_init = float(config.get("gate_init", 2.0))

        if n_fft <= 0 or hop_length <= 0 or n_mels <= 0:
            raise ValueError("n_fft, hop_length and n_mels must be positive.")
        if win_length > n_fft:
            raise ValueError("win_length must not exceed n_fft.")
        if not 0.0 <= f_min < f_max <= sample_rate / 2.0:
            raise ValueError("Require 0 <= f_min < f_max <= sample_rate / 2.")

        self.n_mels = n_mels
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length

        window = torch.hann_window(win_length)
        time_index = torch.arange(win_length, dtype=torch.float32)
        time_index = time_index - (win_length - 1) / 2.0
        # Buffers so .to(device) / state_dict move them with the module.
        self.register_buffer("window", window)
        self.register_buffer("window_time", window * time_index)

        mel_fb = torchaudio.functional.melscale_fbanks(
            n_freqs=n_fft // 2 + 1,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            sample_rate=sample_rate,
            norm="slaney",
            mel_scale="slaney",
        )
        self.register_buffer("mel_fb", mel_fb)  # [n_freqs, n_mels]
        self.register_buffer(
            "mel_fb_norm", mel_fb / mel_fb.sum(dim=0, keepdim=True).clamp_min(1e-8)
        )

        if self.use_phase:
            # One learnable logit per mel band; sigmoid(2.0) ~= 0.88 at init.
            self.band_gate = nn.Parameter(
                torch.full((1, 1, n_mels, 1), self.gate_init)
            )

    @property
    def output_dim(self):
        return self.n_mels

    @property
    def out_channels(self):
        channels = 1
        if self.use_deltas:
            channels += 2
        if self.use_phase:
            channels += 1
        return channels

    def _stft(self, waveform, window):
        return torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            center=self.center,
            return_complex=True,
        )

    def _group_delay(self, waveform):
        spec = self._stft(waveform, self.window)
        spec_t = self._stft(waveform, self.window_time)

        xr, xi = spec.real, spec.imag
        yr, yi = spec_t.real, spec_t.imag

        numerator = xr * yr + xi * yi
        power = (xr * xr + xi * xi).clamp_min(self.eps)
        delay = numerator / power.pow(self.mgd_gamma)
        delay = delay / max(self.phase_scale, self.eps)
        return delay  # [B, n_freqs, T], units of scaled samples

    def _logmel(self, waveform):
        spec = self._stft(waveform, self.window)
        power = spec.real.pow(2) + spec.imag.pow(2)
        # [B, F, T] x [F, n_mels] -> [B, n_mels, T]
        mel = torch.matmul(self.mel_fb.transpose(0, 1), power)
        return torch.log(mel + self.eps)

    @staticmethod
    def _cmvn(x, dim=-1):
        mean = x.mean(dim=dim, keepdim=True)
        std = x.std(dim=dim, keepdim=True, unbiased=False)
        return (x - mean) / (std + 1e-5)

    def forward(self, input_data, mask=None):
        del mask
        if input_data.ndim != 2:
            raise ValueError(
                "PhaseMFCCFrontend expects mono waveforms with shape [Batch, Time]; "
                f"received shape {tuple(input_data.shape)}."
            )

        features = [self._cmvn(self._logmel(input_data)).unsqueeze(1)]

        if self.use_deltas:
            base = features[0]
            delta = torchaudio.functional.compute_deltas(base)
            delta2 = torchaudio.functional.compute_deltas(delta)
            features.extend([delta, delta2])

        if self.use_phase:
            phase = self._group_delay(input_data)  # [B, F, T]
            phase = torch.matmul(self.mel_fb_norm.transpose(0, 1), phase)
            # Remove the per-band mean delay, then bound with tanh.
            phase = phase - phase.mean(dim=-1, keepdim=True)
            phase = torch.tanh(phase).unsqueeze(1)
            gate = torch.sigmoid(self.band_gate)
            phase = phase * gate
            features.append(phase)

        return torch.cat(features, dim=1)  # [B, C, n_mels, T]
