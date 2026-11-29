# ODSS Experiment Plan — Beyond the 10-Epoch Baseline

Date: 2026-11-25
Hardware: RTX 4060 Laptop, 8 GB VRAM, torch 2.8.0+cu128, Python 3.12

## Baseline (frozen)

Model: `wav2vec2-base` (frozen, 768-d) → `Nes2Net` (mean pool) → CrossEntropy.
Budget: 10 epochs, BS 10, Adam 3e-5, wd 1e-4, no augmentation, 64,600 samples (~4.04 s).
Trainable params: 177,290. Train: 21,026 (13,304 spoof / 7,722 bonafide).

| Metric | Val single | Val multi | Test single |
|---|---|---|---|
| EER | 0.2459 | 0.2271 | 0.2399 |
| ACC | 0.7671 | 0.7806 | 0.7662 |
| F1 | 0.7459 | 0.7585 | 0.7469 |
| minDCF | 0.9282 | 0.9247 | 0.8977 |
| loss | 0.5128 | 0.4819 | 0.5100 |

Baseline run: `outputs/ODSS_Colab_Epoch10_Control_20261125_215922`

## Design rule

Every candidate changes **one factor** relative to the baseline or relative to the
primary candidate, so gains can be attributed. Data, seeds, crops, epochs, and metric
configuration stay fixed. Test split is touched only after the run is frozen.

## Candidate matrix

| # | Frontend | Backend | Loss | What it tests | Status |
|---|---|---|---|---|---|
| 0 | wav2vec2-base (frozen) | Nes2Net | CE | baseline | done |
| 1 | **wavlm-base (frozen)** | **AASIST** | **CE** | **SSL choice + spectro-temporal graph backend** | **done: val EER 0.0942, test 0.0961** |
| 2 | wav2vec2-base (frozen) | AASIST | CE | isolates the frontend: same backend/head/LR as candidate 1 | **done: val EER 0.0773, test 0.0738** |
| 3 | wavlm-base (frozen) | Nes2Net | CE | isolates the frontend gain (same backend/LR as baseline) | **done: val EER 0.1662, test 0.1638** |
| 3b | wavlm-base (frozen) | Nes2Net | CE | **continuation of cand 3, epochs 11–15** — budget-limited run extended | **done: val EER 0.1505, test 0.1498** |
| 4 | wavlm-base (frozen) | ECAPA-TDNN | CE | conv/ASP alternative to graph attention | queued |
| 5 | MFCC-64 | AASIST | CE | no-SSL control; measures value of pretraining | queued |
| 6a | phase_mfcc (log-mel + Δ + ΔΔ, 3 ch) | SE_ResNet | CE | new frontend + new backend; no-SSL magnitude control | **done: val EER 0.0144, test 0.0132** |
| 6b | phase_mfcc (+ gated mel-band group delay, 4 ch) | SE_ResNet | CE | **does phase add value?** differs from 6a by one channel | **done: val EER 0.0097, test 0.0085** |

### Why candidate 1 is the primary

- WavLM + AASIST is the canonical strong recipe in the ASVspoof literature: WavLM's
  masked speech modeling gives more spoofing-relevant features than wav2vec2, and
  AASIST's heterogeneous spectro-temporal graph attention is designed for artifacts
  that are localized in both time and frequency.
- Both modules exist and are registry-compatible (`wavlm`, `AASIST`).
- Frozen frontend keeps VRAM (~3 GB) and per-epoch time (~12 min) at baseline levels,
  while AASIST (~0.5 M trainable params) is large enough to learn the decision boundary.
- AASIST's readout (max/avg over time/spectral branches + master node) outputs 160-d
  (`gat_dims=[64, 32]`: 4×32 + 32), matched by the CE head. Input `[B, 201, 768]` → 42
  spectral × 67 temporal nodes after `max_pool2d(3,3)`, which satisfies AASIST's fixed
  42-node positional parameter.

### Hyperparameters (candidate 1)

- Frontend: `microsoft/wavlm-base`, frozen, no SpecAugment.
- Backend: AASIST defaults, `input_dim: 768`.
- Loss: CrossEntropy, class weights `[0.79, 1.43]` (inverse frequency, as baseline).
- Adam, LR **1e-4** (backend trained from scratch; 3e-5 was tuned for the baseline
  backend), wd 1e-4, BS 10, 10 epochs, early stop patience 3 on val EER.
- Selection metric: val EER (min). No test-set peeking.

### Risks / mitigations

- **Overfitting** on 21 k samples: early stop patience 3; watch train-vs-val loss gap.
- **AASIST fixed node count**: 4.04 s input gives exactly 42 spectral nodes; a change to
  `max_len` would break the positional parameter. Keep 64,600.
- **WavLM download**: ~380 MB; verified HF reachable.
- **Fairness**: same seed and split; a single run per config (no seed sweep yet), so
  only large effects (>~0.5 pp EER) should be treated as real.

## Result so far

Held-out test EER (frozen frontend, CE, seed 42; Nes2Net cell 3 shows the 10-epoch run
and, in parentheses, the 15-epoch continuation):

| Frontend | Nes2Net (LR 3e-5) | AASIST (LR 1e-4) |
|---|---|---|
| wav2vec2-base | 0.2399 (baseline) | **0.0738** (cand 2) |
| WavLM-base | 0.1638 (cand 3, 10 ep) / **0.1498** (cand 3b, 15 ep) | 0.0961 (cand 1) |

Test minDCF:

| Frontend | Nes2Net | AASIST |
|---|---|---|
| wav2vec2-base | 0.8977 | **0.4041** |
| WavLM-base | 0.6780 (10 ep) / 0.6824 (15 ep) | 0.5044 |

Findings:

1. **Backend dominates.** Swapping Nes2Net → AASIST improves test EER by 16.6 pp at
   wav2vec2 and 6.8 pp at WavLM (at equal 10-epoch budgets). The best model
   (wav2vec2 + AASIST, 0.0738) is 16.6 pp better than the baseline and needs only
   10.2% genuine rejections at 5% FAR.
2. **The frontend effect is backend-dependent.** WavLM wins by 7.6 pp at Nes2Net but
   loses by 2.2 pp at AASIST — a frontend×backend interaction, not a uniform winner.
3. **The extra 5 epochs were real but small.** Cand 3b (epochs 11–15) improved test EER
   from 0.1638 to 0.1498 (−1.40 pp) and FRR @5% FAR from 32.9% to 29.8%, but minDCF
   ticked *up* (0.6780 → 0.6824). Gains decelerated to ~0.3 pp/epoch and were close to
   saturating by epoch 15. So the 10-epoch budget was somewhat tight, but
   **undertraining explains only ~1.4 pp of the 7.6 pp gap to AASIST** — the backend
   is still the dominant factor.
4. **Caveat on the factorial:** LR differs between backend columns (3e-5 for Nes2Net,
   1e-4 for AASIST), so frontend contrasts (within a row) are clean, but backend
   contrasts include the LR change. Backend gains are large enough to survive that.

Best SSL model: `outputs/ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557` (epoch 9,
test EER 0.0738, minDCF 0.4041).

### Addendum: handcrafted frontend + CNN (candidates 6a/6b)

| Model | Test EER | Test minDCF | FRR @5% FAR |
|---|---|---|---|
| Cand 2: w2v2 + AASIST (best SSL) | 0.0738 | 0.4041 | 10.2% |
| Cand 6a: phase_mfcc (magnitude) + SE-ResNet | 0.0132 | 0.0738 | 0.18% |
| **Cand 6b: phase_mfcc (magnitude + gated phase) + SE-ResNet** | **0.0085** | **0.0427** | **0.0%** |

6b is the lowest in-distribution test EER in the project so far, from a 3 M-parameter
from-scratch model with no pretraining. **But the leave-one-TTS-system-out control shows
most of that margin is vocoder-specific:**

| Test rows | System seen in training (6b) | System held out (LOSO) |
|---|---|---|
| natural + FastPitch | 0.0075 | **0.0986** |
| natural + VITS | 0.0097 | **0.1795** |

Cross-system EER degrades 12–19x, and at the 5% FAR point the held-out models reject
20.5% / 47.6% of genuine speakers (0% for 6b in-distribution). The phase channel is also
only a secondary gain (−0.47 pp EER; magnitude alone reaches 0.0132).

So 6b should be reported as a **within-ODSS, both-systems-seen** result. To compare it
fairly against candidate 2, the SSL model must be run under the same LOSO protocol.

See `docs/PROGRESS_artifact_analysis.md` and `docs/PROGRESS_loso_generalization.md`.

Next candidates, in order of expected value:
- Cand 2 retry at LR 5e-5 (reduce the instability spikes) and/or 12 epochs.
- AASIST with SpecAugment / waveform augmentation (the control recipe disallows it).
- MFCC + AASIST (cand 5) as a no-SSL control — cheap and now directly informative.

Not recommended: extending cand 3 beyond 15 epochs. Gains fell to ~0.3 pp/epoch and the
cell is 7.6 pp behind the best model, so the remaining budget is better spent on the
AASIST recipe.

## Decision gates

1. Candidate 1 beats baseline val EER by a meaningful margin (>0.5 pp) → keep as new
   reference and run candidate 2 to attribute the gain.
2. Candidate 1 is within noise → run candidates 2/3 anyway to separate frontend vs backend.
3. Candidate 1 overfits (train loss << val, EER rising) → lower LR to 5e-5 and/or add
   SpecAugment, re-run before abandoning the architecture.

## Logging

Per-epoch metrics are appended to `docs/PROGRESS_wavlm_base_aasist.md` by
`watch_progress.py` while training runs, including batch-loss checkpoints every 250
batches. Final val single/multi-crop and test results are appended after training.
