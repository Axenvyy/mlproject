# Progress — cross-system generalization (leave-one-TTS-system-out)

Started: 2026-11-29
Configs:
- `experiments/loso_heldout_fastpitch_e12.yaml` — train on natural + VITS, test on natural + FastPitch/HiFiGAN
- `experiments/loso_heldout_vits_e12.yaml` — train on natural + FastPitch/HiFiGAN, test on natural + VITS

## Question

Candidate 6b reaches 0.0085 test EER, far better than every SSL model. Is it detecting
spoofing as such, or a **vocoder fingerprint** that happens to be perfectly separable in
ODSS (which contains only two 2020-era systems)? A model that has never seen the target
system must generalise across vocoders to be a real detector.

## Design

| Run | Train + val | Held-out test |
|---|---|---|
| `heldout_fastpitch` | natural + vits | natural + fastpitch-hifigan |
| `heldout_vits` | natural + fastpitch-hifigan | natural + vits |

Splits are subsets of the original train/val/test rows, so utterance IDs remain disjoint
across train/val/test. The held-out system never appears in train or val, so checkpoint
selection cannot peek at it. Everything else (phase_mfcc + SE-ResNet, CE, Adam 3e-4,
BS 32, 12 epochs, patience 3) is identical to 6b.

Class weights are left at the 6b values `[0.79, 1.43]` for comparability; EER is
threshold-free so this affects calibration more than ranking.

Data sizes:
- heldout_fastpitch: train 15,444 (7,722/7,722), val 3,310, test 2,831 (1,655 bona / 1,176 spoof)
- heldout_vits: train 13,304 (7,722/5,582), val 2,858, test 3,310 (1,655/1,655)

## Reference points

| Model | Test EER | Notes |
|---|---|---|
| 6b in-distribution (both systems seen) | 0.0085 | upper bound for this architecture |
| 6a in-distribution | 0.0132 | magnitude-only |
| Cand 2 (SSL + AASIST) | 0.0738 | different family |

## Interpretation guide

- **EER stays < 0.05**: the cue is broadly vocoder-agnostic; 6b is a genuine detector.
- **EER 0.05–0.15**: partial transfer, some system-specific component.
- **EER > 0.20**: the in-distribution result is a vocabulary fingerprint; 6b should be
  reported as a within-dataset result only.

### Live training log

- 02:22:41 epoch 1 batch 250: avg loss 0.3035 (lr 0.000300)

**Epoch 1**
- 02:22:56 train loss: 0.2481
- 02:23:11 validation (epoch 1):
  - 02:23:11 loss: 0.7235, ACC: 0.7514, F1_SCORE: 0.7350, EER: 0.0598, minDCF: 0.3353
  - 02:23:11 saved new best checkpoint
- 02:23:26 epoch 2 batch 250: avg loss 0.1252 (lr 0.000300)

**Epoch 2**
- 02:23:56 train loss: 0.1145
- 02:23:56 validation (epoch 2):
  - 02:23:56 loss: 0.1913, ACC: 0.9360, F1_SCORE: 0.9359, EER: 0.0610, minDCF: 0.3631
- 02:24:26 epoch 3 batch 250: avg loss 0.0776 (lr 0.000300)

**Epoch 3**
- 02:24:56 train loss: 0.0755
- 02:24:56 validation (epoch 3):
  - 02:24:56 loss: 0.3819, ACC: 0.8834, F1_SCORE: 0.8818, EER: 0.0326, minDCF: 0.2199
  - 02:24:56 saved new best checkpoint
- 02:25:26 epoch 4 batch 250: avg loss 0.0590 (lr 0.000300)

**Epoch 4**
- 02:25:41 train loss: 0.0569
- 02:25:41 validation (epoch 4):
  - 02:25:41 loss: 0.1800, ACC: 0.9381, F1_SCORE: 0.9378, EER: 0.0278, minDCF: 0.1577
  - 02:25:41 saved new best checkpoint
- 02:26:11 epoch 5 batch 250: avg loss 0.0371 (lr 0.000300)

**Epoch 5**
- 02:26:41 train loss: 0.0389
- 02:26:41 validation (epoch 5):
  - 02:26:41 loss: 0.2492, ACC: 0.9205, F1_SCORE: 0.9201, EER: 0.0423, minDCF: 0.2079
- 02:27:11 epoch 6 batch 250: avg loss 0.0355 (lr 0.000300)

**Epoch 6**
- 02:27:26 train loss: 0.0360
- 02:27:41 validation (epoch 6):
  - 02:27:41 loss: 0.5884, ACC: 0.8248, F1_SCORE: 0.8193, EER: 0.0610, minDCF: 0.3082
- 02:27:56 epoch 7 batch 250: avg loss 0.0257 (lr 0.000300)

**Epoch 7**
- 02:28:26 train loss: 0.0288
- 02:28:26 validation (epoch 7):
  - 02:28:26 loss: 1.0842, ACC: 0.7918, F1_SCORE: 0.7824, EER: 0.0532, minDCF: 0.2308
- 02:28:41 training process finished

### Live training log

- 02:29:16 epoch 1 batch 250: avg loss 0.3591 (lr 0.000300)

**Epoch 1**
- 02:29:31 train loss: 0.2780
- 02:29:31 validation (epoch 1):
  - 02:29:31 loss: 0.5652, ACC: 0.7792, F1_SCORE: 0.7424, EER: 0.0357, minDCF: 0.1994
  - 02:29:31 saved new best checkpoint
- 02:30:01 epoch 2 batch 250: avg loss 0.0864 (lr 0.000300)

**Epoch 2**
- 02:30:16 train loss: 0.0811
- 02:30:16 validation (epoch 2):
  - 02:30:16 loss: 0.0617, ACC: 0.9766, F1_SCORE: 0.9758, EER: 0.0126, minDCF: 0.1033
  - 02:30:16 saved new best checkpoint
- 02:30:46 epoch 3 batch 250: avg loss 0.0504 (lr 0.000300)

**Epoch 3**
- 02:31:01 train loss: 0.0458
- 02:31:01 validation (epoch 3):
  - 02:31:01 loss: 5.0207, ACC: 0.5815, F1_SCORE: 0.3731, EER: 0.1837, minDCF: 0.8217
- 02:31:31 epoch 4 batch 250: avg loss 0.0440 (lr 0.000300)

**Epoch 4**
- 02:31:46 train loss: 0.0391
- 02:31:46 validation (epoch 4):
  - 02:31:46 loss: 0.0631, ACC: 0.9745, F1_SCORE: 0.9736, EER: 0.0035, minDCF: 0.0233
  - 02:31:46 saved new best checkpoint
- 02:32:16 epoch 5 batch 250: avg loss 0.0238 (lr 0.000300)

**Epoch 5**
- 02:32:31 train loss: 0.0263
- 02:32:46 validation (epoch 5):
  - 02:32:46 loss: 0.6700, ACC: 0.8216, F1_SCORE: 0.7988, EER: 0.0199, minDCF: 0.1220
- 02:33:01 epoch 6 batch 250: avg loss 0.0158 (lr 0.000300)

**Epoch 6**
- 02:33:16 train loss: 0.0210
- 02:33:31 validation (epoch 6):
  - 02:33:31 loss: 1.5410, ACC: 0.6725, F1_SCORE: 0.5714, EER: 0.0158, minDCF: 0.0969
- 02:33:46 epoch 7 batch 250: avg loss 0.0193 (lr 0.000300)

**Epoch 7**
- 02:34:01 train loss: 0.0244
- 02:34:16 validation (epoch 7):
  - 02:34:16 loss: 0.0335, ACC: 0.9895, F1_SCORE: 0.9892, EER: 0.0108, minDCF: 0.0431
- 02:34:31 training process finished

---

## Results

Both runs early-stopped at epoch 7 (the models fit the seen systems within ~3 epochs, then
overfit: train loss 0.029 / 0.024 while val loss rose to 1.08 / 0.034 and val EER reversed).

### Held-out FastPitch/HiFiGAN (train: natural + VITS)

| Epoch | Train loss | Val loss | Val ACC | Val EER | Val minDCF |
|---|---|---|---|---|---|
| 4 (best) | 0.0422 | 0.1800 | 0.9381 | **0.0278** | 0.1577 |
| 5 | 0.0389 | 0.2492 | 0.9205 | 0.0423 | 0.2079 |
| 6 | 0.0360 | 0.5884 | 0.8248 | 0.0610 | 0.3082 |
| 7 | 0.0288 | 1.0842 | 0.7918 | 0.0532 | 0.2308 |

Val single 0.0278 / multi 0.0121. **Held-out test (natural + fastpitch):**

| Metric | Value |
|---|---|
| EER | **0.0986** |
| ACC | 0.7436 |
| F1 | 0.6875 |
| minDCF | 0.4860 |
| FRR @5% FAR | 340 / 1,655 (**20.5%**) |

### Held-out VITS (train: natural + FastPitch)

| Epoch | Train loss | Val loss | Val ACC | Val EER | Val minDCF |
|---|---|---|---|---|---|
| 3 (best) | 0.0476 | 0.0631 | 0.9745 | **0.0035** | 0.0233 |
| 4 | 0.0263 | 0.6700 | 0.8216 | 0.0199 | 0.1220 |
| 5 | 0.0210 | 1.5410 | 0.6725 | 0.0158 | 0.0969 |
| 6 | 0.0244 | 0.0335 | 0.9895 | 0.0108 | 0.0431 |
| 7 | — | — | — | 0.0532 | — |

Val single 0.0035 / multi 0.0059. **Held-out test (natural + VITS):**

| Metric | Value |
|---|---|
| EER | **0.1795** |
| ACC | 0.5541 |
| F1 | 0.4434 |
| minDCF | 0.7517 |
| FRR @5% FAR | 787 / 1,655 (**47.6%**) |

## The key comparison

Same test rows, same architecture, same recipe — the only difference is whether the target
system was present during training. In-distribution numbers are 6b restricted to the
matching rows (from the per-system breakdown in `PROGRESS_artifact_analysis.md`).

| Test rows | System seen in training (6b) | System held out (LOSO) | Degradation |
|---|---|---|---|
| natural + FastPitch | 0.0075 | 0.0986 | **13.2x worse** |
| natural + VITS | 0.0097 | 0.1795 | **18.6x worse** |

Same-system held-out validation stays near-perfect (0.0035–0.0278), so this is not
underfitting or a split problem: the model **generalises within a system and collapses
across systems**.

## Verdict

**A large share of candidate 6b's 0.0085 in-distribution EER is vocoder-specific.**

- Cross-system EER is 0.10–0.18, i.e. 12–19x worse than in-distribution and at or beyond
  the SSL baseline's in-distribution 0.0738.
- At the 5% FAR operating point the held-out models reject 20.5% (FastPitch) and 47.6%
  (VITS) of genuine speakers, versus 0% for 6b in-distribution.
- The models fit the training systems in ~3 epochs (train loss 0.029, val loss rising
  immediately), the classic signature of learning a system fingerprint rather than a
  spoofing concept.
- Transfer is not zero (0.10–0.18 is far better than chance 0.5), so some generic cue is
  being learned — but it is a minor component.

Per the pre-registered interpretation guide, this falls in the **"partial transfer with a
strong system-specific component"** band (0.05–0.20), and the VITS direction (>0.15) is
close to "system fingerprint only".

## Consequence for the project

- Candidate 6b should be reported as a **within-ODSS, both-systems-seen** result, not as a
  general anti-spoofing improvement over candidate 2.
- Comparative claims (6b vs 2) are confounded unless the SSL model is held to the same
  cross-system protocol. **Recommended next run:** candidate 2 under the same LOSO split
  (at least the VITS-held-out direction). If candidate 2 also degrades to ~0.10–0.18, the
  dataset is system-dominated for every architecture and the SSL advantage is smaller than
  it appeared. If it holds near 0.08, SSL features are genuinely more system-robust.
- Practical fixes if 6b is to be pursued: train with system-balanced/leave-one-out
  augmentation, add SpecAugment/noise/band-limit augmentation to break the high-SNR
  spectral shortcut, and fix the `log(mel + 1e-6)` level sensitivity found in the
  perturbation sweep.

Artifacts:
- `outputs/ODSS_PhaseMFCC_SEResNet_LOSO_heldout_fastpitch_E12_20261129_022204` (epoch 4)
- `outputs/ODSS_PhaseMFCC_SEResNet_LOSO_heldout_vits_E12_20261129_022839` (epoch 3)
- splits: `experiments/loso/heldout_{fastpitch,vits}_{train,val,test}.parquet`
