# Artifact / shortcut analysis — candidate 6b (phase_mfcc + SE-ResNet)

Started: 2026-11-29
Model: `outputs/ODSS_PhaseMFCC_SEResNet_Phase_E12_20261129_014717` (epoch 9, test EER 0.0085)
Scripts: `~/deepfense-local/diag_artifacts.py`, `~/deepfense-local/diag_bands.py`
Raw output: `~/deepfense-local/logs/diag_6b.out`, `diag_6b.json`, `diag_bands_6b.out`

## Purpose

6b achieves 0.0085 test EER, 8.7x better than the best SSL model. Before treating that
as a detector improvement, determine whether the decision relies on
(a) genuine spoofing evidence that generalises, or (b) a low-level artifact of the
ODSS generation pipeline (vocoder spectral signature, level, bandwidth).

All scores use the standard scoring rule `logit[bonafide] - logit[spoof]`; the clean
condition reproduces the official evaluator exactly (EER 0.008468, minDCF 0.042741).

## 1. Waveform perturbations (test split, 4,486 utterances)

| Condition | What it removes | EER | ACC | minDCF |
|---|---|---|---|---|
| clean | — | **0.0085** | 0.9920 | 0.0427 |
| low-pass 8 kHz (16→8→16) | content above 4 kHz | 0.1480 | 0.7882 | 0.6830 |
| low-pass 4 kHz (16→4→16) | content above 2 kHz | 0.2307 | 0.7624 | 0.8803 |
| + white noise, 10 dB SNR | fine spectral detail | 0.4496 | 0.3689 | 0.9965 |
| + white noise, 0 dB SNR | everything | 0.4984 | 0.3689 | 0.9993 |
| gain −20 dB | absolute level | 0.1003 | 0.8957 | 0.5548 |

Reading:

- **4 kHz low-pass is 17x worse than clean**, so a large part of the evidence lives in
  the 4–8 kHz band — the classic region for vocoder aliasing / anti-imaging artifacts.
- **10 dB SNR noise destroys the detector** (EER 45%, essentially chance). Speech at
  10 dB is still fully intelligible, so this is not a "speech is corrupted" effect; the
  cue is a fragile high-SNR spectral detail.
- **−20 dB gain degrades EER 12x** even though the frontend is per-utterance CMVN, which
  should be gain-invariant. The likely leak is the `log(mel + 1e-6)` epsilon floor: at
  −20 dB the additive floor is relatively 100x larger and distorts quiet bands, which
  CMVN then amplifies. That makes the frontend sensitive to absolute level, a defect to
  fix regardless of the artifact question.

## 2. Frontend occlusion (replace a slice with its temporal mean)

| Occlusion | EER | Δ vs clean | Interpretation |
|---|---|---|---|
| band 0–16 (low freqs) | 0.0762 | 9.0x | cue uses low bands |
| band 16–32 | 0.0562 | 6.6x | cue uses low-mid bands |
| band 32–48 | 0.1293 | 15.3x | cue uses high-mid bands |
| band 48–64 (top) | 0.1075 | 12.7x | cue uses top bands |
| channel: phase | 0.0181 | 2.1x | phase is a secondary contributor |
| channel: deltas | 0.1540 | 18.2x | temporal modulation matters |
| channel: log-mel | 0.2156 | 25.5x | static spectrum is the largest single channel |
| all bands flattened | 0.5027 | chance | sanity check passes |

Reading: **no single band carries the decision**. Flattening any one 16-band block costs
6–15x EER, i.e. the evidence is spread across the whole spectrum. That is more consistent
with a broadband spectral-envelope difference than with a narrow-band artifact. The
phase channel contributes only modestly (0.0085 → 0.0181 when removed), matching the
6a/6b ablation.

## Verdict (after the LOSO runs)

The leave-one-TTS-system-out experiment resolves it: **candidate 6b's 0.0085 is largely a
vocoder/system fingerprint, not a general spoofing detector.**

| Evidence | Value | Reading |
|---|---|---|
| Same test rows, system seen vs held out (FastPitch) | 0.0075 → **0.0986** | 13x degradation |
| Same test rows, system seen vs held out (VITS) | 0.0097 → **0.1795** | 19x degradation |
| Same-system held-out val (control) | 0.0035–0.0278 | split is fine |
| 10 dB SNR noise | 0.4496 | chance — fragile high-SNR cue |
| 4 kHz low-pass | 0.2307 | cue lives partly in 4–8 kHz |
| Band occlusion, any single block | 0.056–0.129 | broadband, not one artifact |
| Metadata / duration / format | no shortcut found | not a metadata leak |

The picture is coherent: the model reads a **broadband, high-SNR spectral texture** that
distinguishes each vocoder from natural speech. It learns this within ~3 epochs (train
loss 0.029 with val loss rising), and it transfers only partially to an unseen vocoder.

So 6b is real as a *within-ODSS, both-systems-seen* result, but it must not be presented
as a general anti-spoofing improvement over candidate 2. The correct comparison requires
running candidate 2 under the same cross-system protocol.

## Status

- [x] perturbation sweep
- [x] band/channel occlusion
- [ ] per-band single-feature AUC — first attempt invalid (per-utterance CMVN forces
      per-band mean 0 / std 1); needs the pre-CMVN log-mel. Deprioritised now that the
      LOSO result is decisive.
- [x] leave-one-TTS-system-out training (`PROGRESS_loso_generalization.md`)
- [x] verdict
