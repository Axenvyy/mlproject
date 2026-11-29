# Progress — Phase-Gated MFCC + SE-ResNet (candidates 6b / 6a)

Started: 2026-11-29
Configs:
- `experiments/phase_mfcc_seresnet_phase_e12.yaml` (6b, phase on)
- `experiments/phase_mfcc_seresnet_mag_e12.yaml` (6a, phase off)

Order requested: **6b first, then 6a**.

## Why this experiment

All previous candidates reuse a pretrained SSL frontend. This addendum asks the
complementary question: **how far can a handcrafted, fully from-scratch detector get,
and does phase information add anything?**

Two new components were added to DeepFense (neither existed before):

1. `phase_mfcc` frontend (`deepfense/models/frontends/phase_mfcc.py`)
   - 64-band log-mel, per-utterance CMVN
   - first + second temporal deltas
   - **mel-band modified group delay** (phase), the novel channel:
     `tau(w) = (Xr*Yr + Xi*Yi) / |X|^2`, with `Y` the STFT under the
     time-weighted window `n*w[n]`
   - learnable **per-band gate** on the phase channel (init sigmoid(2.0) = 0.88),
     so the model can suppress mel bands whose phase is unreliable
   - output `[B, C, 64, 404]`, `C = 3` (6a) or `4` (6b)

2. `SE_ResNet` backend (`deepfense/models/backends/se_resnet.py`)
   - input BN, stem conv (stride 2x1), 4 stages x 2 basic blocks
   - widths 32/64/128/256, squeeze-excite after every stage
   - mean+std stats pooling -> linear 256 -> BN -> ReLU, dropout 0.3
   - 2,972,874 params (6b) / 2,972,520 (6a); the 354-param difference is exactly
     the extra stem input channel + input-BN stats + 64 band gates

## Design intent

| # | Frontend channels | Question |
|---|---|---|
| 6b | log-mel, d, dd, **gated group delay** | does phase add value? |
| 6a | log-mel, d, dd | magnitude-only control |

6a and 6b differ by **exactly one input channel**; everything else (backend, head,
optimizer, seed, data, epochs) is identical.

## Preflight

- GPU RTX 4060 Laptop, torch 2.8.0+cu128
- 6b: train batch (32, 64600) -> emb (32, 256), loss 0.8076; val loss 0.7252
- 6a: train batch (32, 64600) -> emb (32, 256), loss 0.7548; val loss 0.7165
- Backward pass verified; band-gate gradient finite and non-zero (|grad| sum 54.1)
- Feature statistics (unit test on noise): log-mel ch std 1.00 after CMVN,
  d 0.34, dd 0.15, phase ch std 0.38 bounded by tanh

## Protocol

Identical data, splits, seed (42), loss (CE, weights [0.79, 1.43]), and schedule:
Adam 3e-4, wd 1e-4, 12 epochs max, early stop patience 3 on val EER, BS 32.
Selection on val only; test split touched once per run after training.

## References (held-out test)

| Model | Test EER | Test minDCF |
|---|---|---|
| Baseline: w2v2 + Nes2Net | 0.2399 | 0.8977 |
| Cand 1: WavLM + AASIST | 0.0961 | 0.5044 |
| Cand 2: w2v2 + AASIST | **0.0738** | **0.4041** |
| Cand 3: WavLM + Nes2Net (10 ep) | 0.1638 | 0.6780 |
| Cand 3b: WavLM + Nes2Net (15 ep) | 0.1498 | 0.6824 |

### Live training log

- 01:47:54 epoch 1 batch 250: avg loss 0.4054 (lr 0.000300)
- 01:48:24 epoch 1 batch 500: avg loss 0.3235 (lr 0.000300)

**Epoch 1**
- 01:48:39 train loss: 0.2868
- 01:48:39 validation (epoch 1):
  - 01:48:39 loss: 3.6374, ACC: 0.6738, F1_SCORE: 0.5004, EER: 0.2344, minDCF: 0.7754
  - 01:48:39 saved new best checkpoint
- 01:49:09 epoch 2 batch 250: avg loss 0.1688 (lr 0.000300)
- 01:49:24 epoch 2 batch 500: avg loss 0.1360 (lr 0.000300)

**Epoch 2**
- 01:49:39 train loss: 0.1283
- 01:49:54 validation (epoch 2):
  - 01:49:54 loss: 0.1818, ACC: 0.9360, F1_SCORE: 0.9292, EER: 0.0465, minDCF: 0.2851
  - 01:49:54 saved new best checkpoint
- 01:50:09 epoch 3 batch 250: avg loss 0.1391 (lr 0.000300)
- 01:50:39 epoch 3 batch 500: avg loss 0.1046 (lr 0.000300)

**Epoch 3**
- 01:50:54 train loss: 0.0959
- 01:51:09 validation (epoch 3):
  - 01:51:09 loss: 0.5147, ACC: 0.8462, F1_SCORE: 0.8140, EER: 0.0430, minDCF: 0.2725
  - 01:51:09 saved new best checkpoint
- 01:51:24 epoch 4 batch 250: avg loss 0.0517 (lr 0.000300)
- 01:51:54 epoch 4 batch 500: avg loss 0.0535 (lr 0.000300)

**Epoch 4**
- 01:52:09 train loss: 0.0542
- 01:52:09 validation (epoch 4):
  - 01:52:09 loss: 8.8697, ACC: 0.4004, F1_SCORE: 0.3256, EER: 0.1167, minDCF: 0.6605
- 01:52:39 epoch 5 batch 250: avg loss 0.1287 (lr 0.000300)
- 01:53:09 epoch 5 batch 500: avg loss 0.0944 (lr 0.000300)

**Epoch 5**
- 01:53:24 train loss: 0.0840
- 01:53:24 validation (epoch 5):
  - 01:53:24 loss: 0.1319, ACC: 0.9508, F1_SCORE: 0.9454, EER: 0.0193, minDCF: 0.1441
  - 01:53:24 saved new best checkpoint
- 01:53:54 epoch 6 batch 250: avg loss 0.0364 (lr 0.000300)
- 01:54:24 epoch 6 batch 500: avg loss 0.0421 (lr 0.000300)

**Epoch 6**
- 01:54:39 train loss: 0.0402
- 01:54:39 validation (epoch 6):
  - 01:54:39 loss: 0.4292, ACC: 0.8699, F1_SCORE: 0.8674, EER: 0.0388, minDCF: 0.2094
- 01:55:09 epoch 7 batch 250: avg loss 0.0769 (lr 0.000300)
- 01:55:39 epoch 7 batch 500: avg loss 0.0608 (lr 0.000300)

**Epoch 7**
- 01:55:54 train loss: 0.0547
- 01:55:54 validation (epoch 7):
  - 01:55:54 loss: 0.0558, ACC: 0.9801, F1_SCORE: 0.9786, EER: 0.0175, minDCF: 0.1423
  - 01:55:54 saved new best checkpoint
- 01:56:24 epoch 8 batch 250: avg loss 0.0333 (lr 0.000300)
- 01:56:39 epoch 8 batch 500: avg loss 0.0286 (lr 0.000300)

**Epoch 8**
- 01:56:54 train loss: 0.0318
- 01:57:09 validation (epoch 8):
  - 01:57:09 loss: 3.7591, ACC: 0.5176, F1_SCORE: 0.4940, EER: 0.0441, minDCF: 0.2601
- 01:57:24 epoch 9 batch 250: avg loss 0.0844 (lr 0.000300)
- 01:57:24 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_PhaseMFCC_SEResNet_Phase_E12_20261129_014717/train.log)
- 01:57:54 epoch 9 batch 500: avg loss 0.0597 (lr 0.000300)

**Epoch 9**
- 01:58:09 train loss: 0.0517
- 01:58:24 validation (epoch 9):
  - 01:58:24 loss: 0.0275, ACC: 0.9891, F1_SCORE: 0.9883, EER: 0.0097, minDCF: 0.0772
  - 01:58:24 saved new best checkpoint
- 01:58:39 epoch 10 batch 250: avg loss 0.0237 (lr 0.000300)
- 01:59:09 epoch 10 batch 500: avg loss 0.0255 (lr 0.000300)

**Epoch 10**
- 01:59:24 train loss: 0.0253
- 01:59:24 validation (epoch 10):
  - 01:59:24 loss: 0.0303, ACC: 0.9876, F1_SCORE: 0.9867, EER: 0.0115, minDCF: 0.0896
- 01:59:54 epoch 11 batch 250: avg loss 0.0301 (lr 0.000300)
- 02:00:24 epoch 11 batch 500: avg loss 0.0263 (lr 0.000300)

**Epoch 11**
- 02:00:39 train loss: 0.0258
- 02:00:39 validation (epoch 11):
  - 02:00:39 loss: 0.0440, ACC: 0.9854, F1_SCORE: 0.9842, EER: 0.0164, minDCF: 0.1113
- 02:01:09 epoch 12 batch 250: avg loss 0.0853 (lr 0.000300)
- 02:01:39 epoch 12 batch 500: avg loss 0.0573 (lr 0.000300)

**Epoch 12**
- 02:01:54 train loss: 0.0499
- 02:01:54 validation (epoch 12):
  - 02:01:54 loss: 0.2047, ACC: 0.9251, F1_SCORE: 0.9222, EER: 0.0186, minDCF: 0.1365
- 02:02:09 training process finished

### Live training log

- 02:02:56 epoch 1 batch 250: avg loss 0.4114 (lr 0.000300)
- 02:03:11 epoch 1 batch 500: avg loss 0.3254 (lr 0.000300)

**Epoch 1**
- 02:03:26 train loss: 0.2863
- 02:03:41 validation (epoch 1):
  - 02:03:41 loss: 0.5577, ACC: 0.8083, F1_SCORE: 0.7587, EER: 0.0563, minDCF: 0.3971
  - 02:03:41 saved new best checkpoint
- 02:03:56 epoch 2 batch 250: avg loss 0.1242 (lr 0.000300)
- 02:04:26 epoch 2 batch 500: avg loss 0.1141 (lr 0.000300)

**Epoch 2**
- 02:04:41 train loss: 0.1097
- 02:04:41 validation (epoch 2):
  - 02:04:41 loss: 0.1099, ACC: 0.9623, F1_SCORE: 0.9596, EER: 0.0381, minDCF: 0.2182
  - 02:04:41 saved new best checkpoint
- 02:05:11 epoch 3 batch 250: avg loss 0.0777 (lr 0.000300)
- 02:05:41 epoch 3 batch 500: avg loss 0.0776 (lr 0.000300)

**Epoch 3**
- 02:05:56 train loss: 0.0725
- 02:05:56 validation (epoch 3):
  - 02:05:56 loss: 0.1400, ACC: 0.9499, F1_SCORE: 0.9447, EER: 0.0297, minDCF: 0.2100
  - 02:05:56 saved new best checkpoint
- 02:06:26 epoch 4 batch 250: avg loss 0.0520 (lr 0.000300)
- 02:06:56 epoch 4 batch 500: avg loss 0.0526 (lr 0.000300)

**Epoch 4**
- 02:07:11 train loss: 0.0556
- 02:07:11 validation (epoch 4):
  - 02:07:11 loss: 0.1047, ACC: 0.9621, F1_SCORE: 0.9599, EER: 0.0206, minDCF: 0.1703
  - 02:07:11 saved new best checkpoint
- 02:07:41 epoch 5 batch 250: avg loss 0.0466 (lr 0.000300)
- 02:07:56 epoch 5 batch 500: avg loss 0.0469 (lr 0.000300)

**Epoch 5**
- 02:08:11 train loss: 0.0475
- 02:08:26 validation (epoch 5):
  - 02:08:26 loss: 0.0695, ACC: 0.9736, F1_SCORE: 0.9719, EER: 0.0144, minDCF: 0.1412
  - 02:08:26 saved new best checkpoint
- 02:08:41 epoch 6 batch 250: avg loss 0.0334 (lr 0.000300)
- 02:09:11 epoch 6 batch 500: avg loss 0.0367 (lr 0.000300)

**Epoch 6**
- 02:09:26 train loss: 0.0376
- 02:09:26 validation (epoch 6):
  - 02:09:26 loss: 0.2257, ACC: 0.9160, F1_SCORE: 0.9131, EER: 0.0224, minDCF: 0.1841
- 02:09:56 epoch 7 batch 250: avg loss 0.0737 (lr 0.000300)
- 02:10:26 epoch 7 batch 500: avg loss 0.0568 (lr 0.000300)

**Epoch 7**
- 02:10:41 train loss: 0.0511
- 02:10:41 validation (epoch 7):
  - 02:10:41 loss: 0.0822, ACC: 0.9727, F1_SCORE: 0.9703, EER: 0.0180, minDCF: 0.1587
- 02:11:11 epoch 8 batch 250: avg loss 0.0275 (lr 0.000300)
- 02:11:26 epoch 8 batch 500: avg loss 0.0306 (lr 0.000300)

**Epoch 8**
- 02:11:41 train loss: 0.0320
- 02:11:56 validation (epoch 8):
  - 02:11:56 loss: 0.2818, ACC: 0.9027, F1_SCORE: 0.8998, EER: 0.0175, minDCF: 0.1370
- 02:12:11 training process finished

---

## Results

Both runs completed. 6b ran first (as requested), then 6a.

### 6b — phase on (4 channels), best epoch 9

| Epoch | Train loss | Val loss | ACC | F1 | EER | minDCF |
|---|---|---|---|---|---|---|
| 1 | 0.2868 | 3.6374 | 0.6738 | 0.5004 | 0.2344 | 0.7754 |
| 2 | 0.1283 | 0.1818 | 0.9360 | 0.9292 | 0.0465 | 0.2851 |
| 3 | 0.0959 | 0.5147 | 0.8462 | 0.8140 | 0.0430 | 0.2725 |
| 4 | 0.0542 | 8.8697 | 0.4004 | 0.3256 | 0.1167 | 0.6605 |
| 5 | 0.0840 | 0.1319 | 0.9508 | 0.9454 | 0.0193 | 0.1441 |
| 6 | 0.0402 | 0.4292 | 0.8699 | 0.8674 | 0.0388 | 0.2094 |
| 7 | 0.0547 | 0.0558 | 0.9801 | 0.9786 | 0.0175 | 0.1423 |
| 8 | 0.0318 | 3.7591 | 0.5176 | 0.4940 | 0.0441 | 0.2601 |
| **9** | 0.0517 | 0.0275 | **0.9891** | **0.9883** | **0.0097** | **0.0772** |
| 10 | 0.0253 | 0.0303 | 0.9876 | 0.9867 | 0.0115 | 0.0896 |
| 11 | 0.0258 | 0.0440 | 0.9854 | 0.9842 | 0.0164 | 0.1113 |
| 12 | 0.0499 | 0.2047 | 0.9251 | 0.9222 | 0.0186 | 0.1365 |

Early stopping fired at epoch 12 (counter 3/3). Best checkpoint epoch 9, step 5,922.

| Mode | EER | ACC | F1 | minDCF | loss |
|---|---|---|---|---|---|
| val single | 0.0097 | 0.9891 | 0.9883 | 0.0772 | 0.0275 |
| val multi | 0.0096 | 0.9916 | 0.9909 | 0.0628 | 0.0224 |
| **test** | **0.0085** | **0.9920** | **0.9914** | **0.0427** | 0.0261 |

5% operating point (in-sample): test threshold −3.1208, spoof accepted 141/2,831 (4.98%),
**genuine rejected 0/1,655 (0.0%)**.

### 6a — magnitude only (3 channels), best epoch 5

| Epoch | Train loss | Val loss | ACC | F1 | EER | minDCF |
|---|---|---|---|---|---|---|
| 1 | 0.2863 | 0.5577 | 0.8083 | 0.7587 | 0.0563 | 0.3971 |
| 2 | 0.1097 | 0.1099 | 0.9623 | 0.9596 | 0.0381 | 0.2182 |
| 3 | 0.0725 | 0.1400 | 0.9499 | 0.9447 | 0.0297 | 0.2100 |
| 4 | 0.0556 | 0.1047 | 0.9621 | 0.9599 | 0.0206 | 0.1703 |
| **5** | 0.0475 | 0.0695 | **0.9736** | **0.9719** | **0.0144** | **0.1412** |
| 6 | 0.0376 | 0.2257 | 0.9160 | 0.9131 | 0.0224 | 0.1841 |
| 7 | 0.0511 | 0.0822 | 0.9727 | 0.9703 | 0.0180 | 0.1587 |
| 8 | 0.0320 | 0.2818 | 0.9027 | 0.8998 | 0.0175 | 0.1370 |

Early stopping at epoch 8. Best checkpoint epoch 5.

| Mode | EER | ACC | F1 | minDCF | loss |
|---|---|---|---|---|---|
| val single | 0.0144 | 0.9736 | 0.9719 | 0.1412 | 0.0695 |
| val multi | 0.0109 | 0.9869 | 0.9860 | 0.1102 | 0.0379 |
| **test** | **0.0132** | 0.9737 | 0.9721 | 0.0738 | 0.0709 |

5% operating point (in-sample): test threshold −0.6045, spoof accepted 141/2,831 (4.98%),
genuine rejected 3/1,655 (0.18%).

### Phase ablation (6b vs 6a — identical except one input channel)

| Metric | 6a magnitude | 6b + phase | Δ |
|---|---|---|---|
| test EER | 0.0132 | **0.0085** | **−0.47 pp (−36% rel.)** |
| test ACC | 0.9737 | **0.9920** | +1.83 pp |
| test F1 | 0.9721 | **0.9914** | +1.93 pp |
| test minDCF | 0.0738 | **0.0427** | −0.0311 |
| genuine rejected @5% FAR | 3/1,655 | **0/1,655** | −3 |

The phase channel is a real, consistent gain, but **it is not the main effect**: magnitude
alone already reaches 0.0132 test EER. So the dominant factor is *the spectrogram-CNN
pipeline itself*, not phase.

### Learned band gates (6b)

`sigmoid(band_gate)`: min 0.673, max 0.862, mean 0.808; **no band below 0.5**.
Eight-band block means: 0.85, 0.83, 0.81, 0.80, 0.79, 0.81, 0.80, 0.78.

Interpretation: the gate moved only slightly from its init (0.88) and did **not**
differentially suppress any band. Two caveats: (a) the input BatchNorm is per-channel, so a
constant per-band scale is partly renormalized away — only the *shape* across bands
survives; (b) the model found phase useful across the whole spectrum. The gating idea is
therefore unproven rather than disproven; it needs either a per-band affine before BN or a
sparsity penalty to be a meaningful mechanism.

### Training stability

Both runs show severe validation-loss spikes (6b: epoch 4 val loss 8.87 with ACC 0.40,
then recovery to 0.0275 at epoch 9). Val EER stayed low throughout because the scores stay
ranked even when calibration collapses. Adam 3e-4 without warmup is hot for this BN-heavy
CNN; 1e-4 or a short warmup should be tried before drawing final conclusions.

---

## Leakage / shortcut audit

A 0.0085 test EER is far outside the range of the SSL models (0.0738 best), so the result
was audited before accepting it.

| Check | Result | Verdict |
|---|---|---|
| Same utterance ID in two splits | train∩val = 0, train∩test = 0, val∩test = 0 | no leakage |
| Same basename across splits | 0 in all pairs | no leakage |
| Audio format | all 16 kHz, mono, PCM_16, both labels | not a format shortcut |
| Duration | bona 2.94 ± 0.91 s, spoof 3.24 ± 1.08 s, heavily overlapping | weak cue only |
| Single global feature (10 stats) | best AUC 0.71 (silence fraction); RMS AUC 0.52 | no trivial shortcut |
| Per source corpus (test EER) | hifi-tts 0.0128, hui-acg 0.0069, openslr-es 0.0052, vctk 0.0063 | uniform |
| Per TTS system (pooled with bona) | vits 0.0097, fastpitch-hifigan 0.0075 | uniform |
| Score separation | bona median +8.2, spoof median −8.7, near-disjoint | clean margin |
| Multi-crop (different audio windows) | 0.0096 vs single 0.0097 | not a padding/crop artifact |

No leakage or metadata shortcut was found. The result generalises across all four source
corpora and both TTS systems.

**Remaining risk:** every spoof in ODSS comes from two 2020-era vocoders (VITS,
FastPitch+HiFiGAN). The model may be detecting vocoder-specific spectral texture that is
near-perfectly separable *within this dataset* without being a general anti-spoofing
detector. The decisive control is a **leave-one-system-out run**: train without
`fastpitch-hifigan`, evaluate on fastpitch-only test rows. If EER stays near 0.01 the cue
is vocoder-general; if it collapses to 0.2–0.4 the model is exploiting a system signature.

## Provisional standing

| Model | Test EER | Test minDCF | FRR @5% FAR |
|---|---|---|---|
| Baseline: w2v2 + Nes2Net | 0.2399 | 0.8977 | 61.9% |
| Cand 2: w2v2 + AASIST (prev best) | 0.0738 | 0.4041 | 10.2% |
| Cand 3b: WavLM + Nes2Net (15 ep) | 0.1498 | 0.6824 | 29.8% |
| **Cand 6b: phase_mfcc + SE-ResNet** | **0.0085** | **0.0427** | **0.0%** |

Artifacts:
- 6b: `outputs/ODSS_PhaseMFCC_SEResNet_Phase_E12_20261129_014717` (epoch 9)
- 6a: `outputs/ODSS_PhaseMFCC_SEResNet_Mag_E12_20261129_020218` (epoch 5)

---

## Important caveat added 2026-11-29: cross-system generalisation

The 0.0085 test EER is a **within-ODSS, both-systems-seen** result. A leave-one-TTS-system
-out control (train on natural + one vocoder, test on the other) degrades to
**0.0986** (held-out FastPitch) and **0.1795** (held-out VITS), i.e. 12–19x worse, with
FRR @5% FAR of 20.5% and 47.6% instead of 0%.

Perturbation tests agree: 10 dB SNR noise → 0.45 EER, 4 kHz low-pass → 0.23 EER, and band
occlusion shows a broadband rather than single-band cue. The model is largely reading a
high-SNR vocoder spectral signature.

Full analysis: `docs/PROGRESS_artifact_analysis.md` and
`docs/PROGRESS_loso_generalization.md`. Do not quote 0.0085 as a general anti-spoofing
improvement without that caveat.
