# Progress — WavLM-base + Nes2Net (candidate 3)

Started: 2026-11-28
Config: `experiments/wavlm_base_nes2net_e10.yaml`
Plan: `docs/EXPERIMENT_PLAN.md`

Purpose: exact baseline recipe (Nes2Net backend, CE-768, Adam 3e-5, wd 1e-4, seed 42,
10 epochs) with **only the frontend swapped** from wav2vec2-base to WavLM-base. This is
the second, independent estimate of the frontend effect, measured at the *baseline*
backend rather than at AASIST.

Architecture: `microsoft/wavlm-base` (frozen, 768-d) → `Nes2Net` (mean pool) → CrossEntropy
Trainable params expected: 177,290 (same backend as baseline).

## References

| Model | Val EER single | Val EER multi | Test EER | Test minDCF |
|---|---|---|---|---|
| Baseline: w2v2 + Nes2Net (3e-5) | 0.2459 | 0.2271 | 0.2399 | 0.8977 |
| Cand 1: WavLM + AASIST (1e-4) | 0.0942 | 0.0822 | 0.0961 | 0.5044 |
| Cand 2: w2v2 + AASIST (1e-4) | 0.0773 | 0.0653 | 0.0738 | 0.4041 |

Expected comparison: cand 3 − baseline = pure WavLM effect at fixed backend and LR.

## Preflight

- GPU: RTX 4060 Laptop, torch 2.8.0+cu128
- Params: total 94,559,226 / **trainable 177,290** — exactly the baseline backend size
- Train batch (10, 64600) → embeddings (10, 768), loss 0.8253; backward OK
- Val batch (8, 64600) → embeddings (8, 768), loss 0.8593
- WavLM weights cached from candidate 1

Expected: ~11–12 min/epoch, 10 epochs max, early stop patience 3.

### Live training log

- 12:12:07 epoch 1 batch 250: avg loss 0.6858 (lr 0.000030)
- 12:13:22 epoch 1 batch 500: avg loss 0.6729 (lr 0.000030)
- 12:14:37 epoch 1 batch 750: avg loss 0.6557 (lr 0.000030)
- 12:15:52 epoch 1 batch 1000: avg loss 0.6396 (lr 0.000030)
- 12:17:07 epoch 1 batch 1250: avg loss 0.6275 (lr 0.000030)
- 12:18:22 epoch 1 batch 1500: avg loss 0.6164 (lr 0.000030)
- 12:19:37 epoch 1 batch 1750: avg loss 0.6072 (lr 0.000030)
- 12:20:52 epoch 1 batch 2000: avg loss 0.6007 (lr 0.000030)
- 12:20:52 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_Nes2Net_E10_20261128_121045/train.log)

**Epoch 1**
- 12:21:22 train loss: 0.5968
- 12:22:37 validation (epoch 1):
  - 12:22:37 loss: 0.5334, ACC: 0.6426, F1_SCORE: 0.6404, EER: 0.3239, minDCF: 0.7975
  - 12:22:37 saved new best checkpoint
- 12:23:52 epoch 2 batch 250: avg loss 0.5353 (lr 0.000030)
- 12:25:07 epoch 2 batch 500: avg loss 0.5400 (lr 0.000030)
- 12:26:22 epoch 2 batch 750: avg loss 0.5314 (lr 0.000030)
- 12:27:37 epoch 2 batch 1000: avg loss 0.5327 (lr 0.000030)
- 12:28:52 epoch 2 batch 1250: avg loss 0.5308 (lr 0.000030)
- 12:30:07 epoch 2 batch 1500: avg loss 0.5301 (lr 0.000030)
- 12:30:52 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_Nes2Net_E10_20261128_121045/train.log)
- 12:31:22 epoch 2 batch 1750: avg loss 0.5285 (lr 0.000030)
- 12:32:37 epoch 2 batch 2000: avg loss 0.5263 (lr 0.000030)

**Epoch 2**
- 12:33:07 train loss: 0.5247
- 12:34:22 validation (epoch 2):
  - 12:34:22 loss: 0.4880, ACC: 0.7155, F1_SCORE: 0.6996, EER: 0.2943, minDCF: 0.7600
  - 12:34:22 saved new best checkpoint
- 12:35:37 epoch 3 batch 250: avg loss 0.5056 (lr 0.000030)
- 12:36:52 epoch 3 batch 500: avg loss 0.5087 (lr 0.000030)
- 12:38:07 epoch 3 batch 750: avg loss 0.5050 (lr 0.000030)
- 12:39:22 epoch 3 batch 1000: avg loss 0.4997 (lr 0.000030)
- 12:40:37 epoch 3 batch 1250: avg loss 0.4981 (lr 0.000030)
- 12:40:52 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_Nes2Net_E10_20261128_121045/train.log)
- 12:41:52 epoch 3 batch 1500: avg loss 0.4960 (lr 0.000030)
- 12:43:07 epoch 3 batch 1750: avg loss 0.4937 (lr 0.000030)
- 12:44:22 epoch 3 batch 2000: avg loss 0.4923 (lr 0.000030)

**Epoch 3**
- 12:44:52 train loss: 0.4916
- 12:46:07 validation (epoch 3):
  - 12:46:07 loss: 0.4488, ACC: 0.7616, F1_SCORE: 0.7476, EER: 0.2489, minDCF: 0.7449
  - 12:46:07 saved new best checkpoint
- 12:47:22 epoch 4 batch 250: avg loss 0.4574 (lr 0.000030)
- 12:48:37 epoch 4 batch 500: avg loss 0.4553 (lr 0.000030)
- 12:49:52 epoch 4 batch 750: avg loss 0.4561 (lr 0.000030)
- 12:50:52 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_Nes2Net_E10_20261128_121045/train.log)
- 12:51:07 epoch 4 batch 1000: avg loss 0.4534 (lr 0.000030)
- 12:52:22 epoch 4 batch 1250: avg loss 0.4516 (lr 0.000030)
- 12:53:37 epoch 4 batch 1500: avg loss 0.4503 (lr 0.000030)
- 12:54:52 epoch 4 batch 1750: avg loss 0.4520 (lr 0.000030)
- 12:56:07 epoch 4 batch 2000: avg loss 0.4527 (lr 0.000030)

**Epoch 4**
- 12:56:37 train loss: 0.4532
- 12:57:52 validation (epoch 4):
  - 12:57:52 loss: 0.4399, ACC: 0.7760, F1_SCORE: 0.7634, EER: 0.2302, minDCF: 0.7176
  - 12:57:52 saved new best checkpoint
- 12:59:07 epoch 5 batch 250: avg loss 0.4287 (lr 0.000030)
- 13:00:22 epoch 5 batch 500: avg loss 0.4324 (lr 0.000030)
- 13:00:52 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_Nes2Net_E10_20261128_121045/train.log)
- 13:01:37 epoch 5 batch 750: avg loss 0.4376 (lr 0.000030)
- 13:02:52 epoch 5 batch 1000: avg loss 0.4351 (lr 0.000030)
- 13:04:07 epoch 5 batch 1250: avg loss 0.4345 (lr 0.000030)
- 13:05:22 epoch 5 batch 1500: avg loss 0.4330 (lr 0.000030)
- 13:06:37 epoch 5 batch 1750: avg loss 0.4301 (lr 0.000030)
- 13:07:52 epoch 5 batch 2000: avg loss 0.4282 (lr 0.000030)

**Epoch 5**
- 13:08:22 train loss: 0.4287
- 13:09:37 validation (epoch 5):
  - 13:09:37 loss: 0.3882, ACC: 0.8055, F1_SCORE: 0.7916, EER: 0.2096, minDCF: 0.7099
  - 13:09:37 saved new best checkpoint
- 13:10:52 epoch 6 batch 250: avg loss 0.4127 (lr 0.000030)
- 13:10:52 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_Nes2Net_E10_20261128_121045/train.log)
- 13:12:07 epoch 6 batch 500: avg loss 0.4065 (lr 0.000030)
- 13:13:22 epoch 6 batch 750: avg loss 0.4124 (lr 0.000030)
- 13:14:37 epoch 6 batch 1000: avg loss 0.4119 (lr 0.000030)
- 13:15:52 epoch 6 batch 1250: avg loss 0.4150 (lr 0.000030)
- 13:17:07 epoch 6 batch 1500: avg loss 0.4150 (lr 0.000030)
- 13:18:22 epoch 6 batch 1750: avg loss 0.4140 (lr 0.000030)
- 13:19:37 epoch 6 batch 2000: avg loss 0.4122 (lr 0.000030)

**Epoch 6**
- 13:20:07 train loss: 0.4123
- 13:20:52 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_Nes2Net_E10_20261128_121045/train.log)
- 13:21:22 validation (epoch 6):
  - 13:21:22 loss: 0.3873, ACC: 0.8046, F1_SCORE: 0.7952, EER: 0.1952, minDCF: 0.7076
  - 13:21:22 saved new best checkpoint
- 13:22:37 epoch 7 batch 250: avg loss 0.4119 (lr 0.000030)
- 13:23:52 epoch 7 batch 500: avg loss 0.4121 (lr 0.000030)
- 13:25:07 epoch 7 batch 750: avg loss 0.4086 (lr 0.000030)
- 13:26:23 epoch 7 batch 1000: avg loss 0.4074 (lr 0.000030)
- 13:27:38 epoch 7 batch 1250: avg loss 0.4013 (lr 0.000030)
- 13:28:53 epoch 7 batch 1500: avg loss 0.3967 (lr 0.000030)
- 13:30:08 epoch 7 batch 1750: avg loss 0.3929 (lr 0.000030)
- 13:30:53 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_Nes2Net_E10_20261128_121045/train.log)
- 13:31:23 epoch 7 batch 2000: avg loss 0.3926 (lr 0.000030)

**Epoch 7**
- 13:31:53 train loss: 0.3923
- 13:33:08 validation (epoch 7):
  - 13:33:08 loss: 0.3556, ACC: 0.8247, F1_SCORE: 0.8110, EER: 0.1848, minDCF: 0.6966
  - 13:33:08 saved new best checkpoint
- 13:34:23 epoch 8 batch 250: avg loss 0.3718 (lr 0.000030)
- 13:35:38 epoch 8 batch 500: avg loss 0.3801 (lr 0.000030)
- 13:36:53 epoch 8 batch 750: avg loss 0.3754 (lr 0.000030)
- 13:38:08 epoch 8 batch 1000: avg loss 0.3802 (lr 0.000030)
- 13:39:23 epoch 8 batch 1250: avg loss 0.3764 (lr 0.000030)
- 13:40:38 epoch 8 batch 1500: avg loss 0.3781 (lr 0.000030)
- 13:40:53 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_Nes2Net_E10_20261128_121045/train.log)
- 13:41:53 epoch 8 batch 1750: avg loss 0.3806 (lr 0.000030)
- 13:43:08 epoch 8 batch 2000: avg loss 0.3808 (lr 0.000030)

**Epoch 8**
- 13:43:38 train loss: 0.3803
- 13:44:53 validation (epoch 8):
  - 13:44:53 loss: 0.3564, ACC: 0.8243, F1_SCORE: 0.8139, EER: 0.1790, minDCF: 0.6951
  - 13:44:53 saved new best checkpoint
- 13:46:08 epoch 9 batch 250: avg loss 0.3627 (lr 0.000030)
- 13:47:23 epoch 9 batch 500: avg loss 0.3706 (lr 0.000030)
- 13:48:38 epoch 9 batch 750: avg loss 0.3698 (lr 0.000030)
- 13:49:53 epoch 9 batch 1000: avg loss 0.3697 (lr 0.000030)
- 13:50:53 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_Nes2Net_E10_20261128_121045/train.log)
- 13:51:08 epoch 9 batch 1250: avg loss 0.3710 (lr 0.000030)
- 13:52:23 epoch 9 batch 1500: avg loss 0.3691 (lr 0.000030)
- 13:53:38 epoch 9 batch 1750: avg loss 0.3688 (lr 0.000030)
- 13:54:53 epoch 9 batch 2000: avg loss 0.3688 (lr 0.000030)

**Epoch 9**
- 13:55:23 train loss: 0.3676
- 13:56:38 validation (epoch 9):
  - 13:56:38 loss: 0.3369, ACC: 0.8336, F1_SCORE: 0.8211, EER: 0.1722, minDCF: 0.6858
  - 13:56:38 saved new best checkpoint
- 13:57:53 epoch 10 batch 250: avg loss 0.3520 (lr 0.000030)
- 13:59:08 epoch 10 batch 500: avg loss 0.3489 (lr 0.000030)
- 14:00:23 epoch 10 batch 750: avg loss 0.3514 (lr 0.000030)
- 14:00:53 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_Nes2Net_E10_20261128_121045/train.log)
- 14:01:38 epoch 10 batch 1000: avg loss 0.3461 (lr 0.000030)
- 14:02:53 epoch 10 batch 1250: avg loss 0.3502 (lr 0.000030)
- 14:04:08 epoch 10 batch 1500: avg loss 0.3546 (lr 0.000030)
- 14:05:23 epoch 10 batch 1750: avg loss 0.3555 (lr 0.000030)
- 14:06:38 epoch 10 batch 2000: avg loss 0.3554 (lr 0.000030)

**Epoch 10**
- 14:07:08 train loss: 0.3566
- 14:08:23 validation (epoch 10):
  - 14:08:23 loss: 0.3399, ACC: 0.8287, F1_SCORE: 0.8207, EER: 0.1662, minDCF: 0.6842
  - 14:08:23 saved new best checkpoint
- 14:08:38 training process finished

## Final results — best checkpoint is epoch 10

| Epoch | Train loss | Val loss | ACC | F1 | EER | minDCF |
|---|---|---|---|---|---|---|
| 1 | 0.5968 | 0.5334 | 0.6426 | 0.6404 | 0.3239 | 0.7975 |
| 2 | 0.5247 | 0.4880 | 0.7155 | 0.6996 | 0.2943 | 0.7600 |
| 3 | 0.4916 | 0.4488 | 0.7616 | 0.7476 | 0.2489 | 0.7449 |
| 4 | 0.4532 | 0.4399 | 0.7760 | 0.7634 | 0.2302 | 0.7176 |
| 5 | 0.4287 | 0.3882 | 0.8055 | 0.7916 | 0.2096 | 0.7099 |
| 6 | 0.4123 | 0.3873 | 0.8046 | 0.7952 | 0.1952 | 0.7076 |
| 7 | 0.3923 | 0.3556 | 0.8247 | 0.8110 | 0.1848 | 0.6966 |
| 8 | 0.3803 | 0.3564 | 0.8243 | 0.8139 | 0.1790 | 0.6951 |
| 9 | 0.3676 | 0.3369 | 0.8336 | 0.8211 | 0.1722 | 0.6858 |
| 10 | 0.3566 | 0.3399 | 0.8287 | 0.8207 | **0.1662** | **0.6842** |

Unlike candidate 1, this run had **not** saturated at epoch 10: train and val loss were
still falling and EER improved monotonically at ~0.5–0.7 pp/epoch. The 10-epoch budget,
not capacity, is the limiting factor here.

### Validation of best_model.pth (epoch 10)

| Mode | EER | ACC | F1 | minDCF | loss |
|---|---|---|---|---|---|
| single-crop | 0.1662 | 0.8287 | 0.8207 | 0.6842 | 0.3399 |
| multi-crop | **0.1522** | 0.8520 | 0.8427 | **0.6183** | 0.2994 |

### Held-out test (epoch 10)

| Metric | Baseline (w2v2 + Nes2Net) | Cand 3 (WavLM + Nes2Net) | Δ |
|---|---|---|---|
| EER | 0.2399 | **0.1638** | **−7.61 pp** |
| ACC | 0.7662 | **0.8308** | +6.46 pp |
| F1 | 0.7469 | **0.8232** | +7.63 pp |
| minDCF | 0.8977 | **0.6780** | −0.2197 |
| loss | 0.5100 | **0.3446** | −0.1654 |

### 5% operating point (in-sample diagnostic)

| Split / mode | threshold | spoof accepted | genuine rejected |
|---|---|---|---|
| val single | 1.1776 | 142 / 2,858 (4.97%) | 561 / 1,655 (33.9%) |
| val multi | 0.8249 | 142 / 2,858 (4.97%) | 501 / 1,655 (30.3%) |
| test | 1.1662 | 141 / 2,831 (4.98%) | 545 / 1,655 (32.9%) |

### Interpretation

At the Nes2Net backend, WavLM beats wav2vec2 by 7.6 pp test EER. But the best model is
still wav2vec2 + AASIST (0.0738), so WavLM's gain here does not change the ranking.
The frontend effect is **backend-dependent** (positive at Nes2Net, negative at AASIST),
i.e. there is a frontend×backend interaction rather than one uniformly better frontend.

Artifacts:
- `best_model.pth` (epoch 10, step 21,030, best val EER 0.1662)
- `val_singlecrop_20261128_140826_069194/`, `val_multicrop_20261128_140946_093581/`
- `test_singlecrop_20261128_141141_427278/` (results.json, predictions, operating point)
- `results/metrics_epoch*/`, `plots/`, `train.log`, `config.yaml`

---

# Continuation: 5 extra epochs (11–15)

Started: 2026-11-29
Config: `experiments/wavlm_base_nes2net_e15_cont.yaml`
Run: `outputs/ODSS_WavLM_Base_Nes2Net_E15_Cont_*`

Rationale: the 10-epoch run was still improving monotonically at the budget limit
(val EER 0.1662 at epoch 10, train and val loss both still falling, ~0.5–0.7 pp EER
gained per epoch). This continuation resumes from `best_model.pth` (epoch 10,
step 21,030) with an unchanged recipe — same frontend, backend, loss, optimizer
state, LR 3e-5, seed 42, batch size 10 — and extends `epochs` to 15. Nothing else
changes, so any improvement is attributable to the longer budget.

Resume mechanics: the checkpoint has `batch_idx: None` (end-of-epoch save), so
training restarts cleanly at epoch 11 with the optimizer state restored. Early
stopping still monitors val EER with patience 3, compared against the carried-over
best of 0.1662.


### Live training log

- 00:18:56 epoch 11 batch 250: avg loss 0.3396 (lr 0.000030)
- 00:20:11 epoch 11 batch 500: avg loss 0.3487 (lr 0.000030)
- 00:21:26 epoch 11 batch 750: avg loss 0.3532 (lr 0.000030)
- 00:22:41 epoch 11 batch 1000: avg loss 0.3516 (lr 0.000030)
- 00:23:56 epoch 11 batch 1250: avg loss 0.3514 (lr 0.000030)
- 00:25:11 epoch 11 batch 1500: avg loss 0.3494 (lr 0.000030)
- 00:26:26 epoch 11 batch 1750: avg loss 0.3498 (lr 0.000030)
- 00:27:26 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_Nes2Net_E15_Cont_20261129_001720/train.log)
- 00:27:56 epoch 11 batch 2000: avg loss 0.3490 (lr 0.000030)

**Epoch 11**
- 00:28:26 train loss: 0.3480
- 00:29:41 validation (epoch 11):
  - 00:29:42 loss: 0.3265, ACC: 0.8442, F1_SCORE: 0.8335, EER: 0.1589, minDCF: 0.6734
  - 00:29:42 saved new best checkpoint
- 00:30:57 epoch 12 batch 250: avg loss 0.3726 (lr 0.000030)
- 00:32:12 epoch 12 batch 500: avg loss 0.3527 (lr 0.000030)
- 00:33:27 epoch 12 batch 750: avg loss 0.3480 (lr 0.000030)
- 00:34:42 epoch 12 batch 1000: avg loss 0.3369 (lr 0.000030)
- 00:35:57 epoch 12 batch 1250: avg loss 0.3389 (lr 0.000030)
- 00:37:27 epoch 12 batch 1500: avg loss 0.3410 (lr 0.000030)
- 00:37:27 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_Nes2Net_E15_Cont_20261129_001720/train.log)
- 00:38:42 epoch 12 batch 1750: avg loss 0.3391 (lr 0.000030)
- 00:39:57 epoch 12 batch 2000: avg loss 0.3378 (lr 0.000030)

**Epoch 12**
- 00:40:27 train loss: 0.3386
- 00:41:42 validation (epoch 12):
  - 00:41:42 loss: 0.3228, ACC: 0.8440, F1_SCORE: 0.8342, EER: 0.1613, minDCF: 0.6768
- 00:42:57 epoch 13 batch 250: avg loss 0.3248 (lr 0.000030)
- 00:44:12 epoch 13 batch 500: avg loss 0.3382 (lr 0.000030)
- 00:45:27 epoch 13 batch 750: avg loss 0.3339 (lr 0.000030)
- 00:46:57 epoch 13 batch 1000: avg loss 0.3292 (lr 0.000030)
- 00:47:27 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_Nes2Net_E15_Cont_20261129_001720/train.log)
- 00:48:12 epoch 13 batch 1250: avg loss 0.3277 (lr 0.000030)
- 00:49:27 epoch 13 batch 1500: avg loss 0.3319 (lr 0.000030)
- 00:50:42 epoch 13 batch 1750: avg loss 0.3328 (lr 0.000030)
- 00:51:57 epoch 13 batch 2000: avg loss 0.3308 (lr 0.000030)

**Epoch 13**
- 00:52:27 train loss: 0.3320
- 00:53:42 validation (epoch 13):
  - 00:53:42 loss: 0.3145, ACC: 0.8522, F1_SCORE: 0.8401, EER: 0.1582, minDCF: 0.6569
  - 00:53:42 saved new best checkpoint
- 00:54:57 epoch 14 batch 250: avg loss 0.3172 (lr 0.000030)
- 00:56:27 epoch 14 batch 500: avg loss 0.3275 (lr 0.000030)
- 00:57:27 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_Nes2Net_E15_Cont_20261129_001720/train.log)
- 00:57:42 epoch 14 batch 750: avg loss 0.3245 (lr 0.000030)
- 00:58:57 epoch 14 batch 1000: avg loss 0.3225 (lr 0.000030)
- 01:00:12 epoch 14 batch 1250: avg loss 0.3195 (lr 0.000030)
- 01:01:27 epoch 14 batch 1500: avg loss 0.3211 (lr 0.000030)
- 01:02:42 epoch 14 batch 1750: avg loss 0.3181 (lr 0.000030)
- 01:03:57 epoch 14 batch 2000: avg loss 0.3192 (lr 0.000030)

**Epoch 14**
- 01:04:27 train loss: 0.3182
- 01:05:42 validation (epoch 14):
  - 01:05:42 loss: 0.3399, ACC: 0.8398, F1_SCORE: 0.8336, EER: 0.1522, minDCF: 0.6796
  - 01:05:42 saved new best checkpoint
- 01:07:12 epoch 15 batch 250: avg loss 0.3036 (lr 0.000030)
- 01:07:27 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_Nes2Net_E15_Cont_20261129_001720/train.log)
- 01:08:27 epoch 15 batch 500: avg loss 0.3020 (lr 0.000030)
- 01:09:42 epoch 15 batch 750: avg loss 0.3026 (lr 0.000030)
- 01:10:57 epoch 15 batch 1000: avg loss 0.3080 (lr 0.000030)
- 01:12:12 epoch 15 batch 1250: avg loss 0.3074 (lr 0.000030)
- 01:13:27 epoch 15 batch 1500: avg loss 0.3080 (lr 0.000030)
- 01:14:42 epoch 15 batch 1750: avg loss 0.3061 (lr 0.000030)
- 01:16:12 epoch 15 batch 2000: avg loss 0.3095 (lr 0.000030)

**Epoch 15**
- 01:16:42 train loss: 0.3107
- 01:17:27 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_Nes2Net_E15_Cont_20261129_001720/train.log)
- 01:17:57 validation (epoch 15):
  - 01:17:57 loss: 0.3091, ACC: 0.8549, F1_SCORE: 0.8433, EER: 0.1505, minDCF: 0.6620
  - 01:17:57 saved new best checkpoint
- 01:18:12 training process finished
## Final results of the continuation — best checkpoint is epoch 15

| Epoch | Train loss | Val loss | ACC | F1 | EER | minDCF |
|---|---|---|---|---|---|---|
| 10 (carried over) | 0.3566 | 0.3399 | 0.8287 | 0.8207 | 0.1662 | 0.6842 |
| 11 | 0.3480 | 0.3265 | 0.8442 | 0.8335 | 0.1589 | 0.6734 |
| 12 | 0.3386 | 0.3228 | 0.8440 | 0.8342 | 0.1613 | 0.6768 |
| 13 | 0.3320 | 0.3145 | 0.8522 | 0.8401 | 0.1582 | **0.6569** |
| 14 | 0.3182 | 0.3399 | 0.8398 | 0.8336 | 0.1522 | 0.6796 |
| 15 | 0.3107 | 0.3091 | **0.8549** | **0.8433** | **0.1505** | 0.6620 |

Training ran the full 15 epochs (no early stop triggered: epochs 13–15 all set a new best
EER, resetting the patience counter). Epoch 15 is the selected checkpoint (step 31,545).

Improvement per epoch decelerated sharply versus the first 10 epochs: the continuation
gained 1.57 pp val EER over 5 epochs (~0.31 pp/epoch), against ~1.7 pp/epoch early in the
original run. Val loss and EER also decoupled at epoch 14 (val loss spiked to 0.3399 while
EER improved to 0.1522), and minDCF peaked at epoch 13 (0.6569), not at the EER-selected
epoch 15 (0.6620). The model is close to saturating at this capacity/LR.

### Validation of best_model.pth (epoch 15)

| Mode | EER | ACC | F1 | minDCF | loss |
|---|---|---|---|---|---|
| single-crop | 0.1505 | 0.8549 | 0.8433 | 0.6620 | 0.3091 |
| multi-crop | **0.1299** | 0.8741 | 0.8616 | **0.5867** | 0.2756 |

### Held-out test (epoch 15)

| Metric | Cand 3 (10 ep) | Cand 3b (15 ep) | Δ |
|---|---|---|---|
| EER | 0.1638 | **0.1498** | **−1.40 pp** |
| ACC | 0.8308 | **0.8622** | +3.14 pp |
| F1 | 0.8232 | **0.8511** | +2.79 pp |
| minDCF | 0.6780 | 0.6824 | +0.0044 (worse) |
| loss | 0.3446 | **0.3121** | −0.0325 |

Versus the original baseline (w2v2 + Nes2Net, test EER 0.2399), the 15-epoch WavLM +
Nes2Net model is **9.0 pp better**. It remains **7.6 pp behind** the best model
(w2v2 + AASIST, 0.0738).

Test EER (0.1498) matches val single-crop (0.1505) closely, so the checkpoint generalises
and the extra epochs did not overfit the validation split.

### 5% operating point (in-sample diagnostic)

| Split / mode | threshold | spoof accepted | genuine rejected |
|---|---|---|---|
| val single | 0.8584 | 142 / 2,858 (4.97%) | 524 / 1,655 (31.7%) |
| val multi | 0.4111 | 142 / 2,858 (4.97%) | 461 / 1,655 (27.9%) |
| test | 0.7865 | 141 / 2,831 (4.98%) | 494 / 1,655 (29.8%) |

Genuine rejections at 5% FAR improved from 32.9% (10 epochs) to 29.8% (15 epochs) on
test, versus 61.9% for the baseline.

### Interpretation

The extra budget was real but small: +5 epochs bought 1.4 pp test EER. That confirms the
10-epoch run was somewhat undertrained, but **undertraining was not what separated this
cell from AASIST** — the backend gap is ~7.6 pp, an order of magnitude larger than what
5 more epochs recovered. Extending further (20–25 epochs) would likely yield diminishing
returns of a few tenths of a pp and is not worth prioritizing over backend/recipe work.

Artifacts:
- `best_model.pth` (epoch 15, step 31,545, best val EER 0.1505)
- `val_singlecrop_20261129_011755_267115/`, `val_multicrop_20261129_011915_544390/`
- `test_singlecrop_20261129_012112_945881/` (results.json, predictions, operating point)
- `results/metrics_epoch*/`, `plots/`, `train.log`, `config.yaml`
