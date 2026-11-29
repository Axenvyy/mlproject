# Progress — WavLM-base + AASIST (candidate 1)

Started: 2026-11-25
Config: `experiments/wavlm_base_aasist_e10.yaml`
Plan: `docs/EXPERIMENT_PLAN.md`

Architecture: `microsoft/wavlm-base` (frozen, 768-d) → `AASIST` (graph attention) → CrossEntropy
Budget: 10 epochs, BS 10, Adam 1e-4, wd 1e-4, early stop patience 3 on val EER.

Reference (10-epoch baseline, wav2vec2-base + Nes2Net): val EER 0.2459 single / 0.2271 multi,
test EER 0.2399, minDCF 0.9282 val / 0.8977 test.

## Preflight

- GPU: RTX 4060 Laptop, torch 2.8.0+cu128
- Params: total 94,796,410 / **trainable 414,474** (WavLM frozen, AASIST + CE head trained)
- Train batch (10, 64600) → embeddings (10, 160), loss 1.3760; backward OK
- Val batch (8, 64600) → embeddings (8, 160), loss 0.6977
- Fixed: CE head `embedding_dim` 320 → 160 after discovering AASIST's actual readout width
- Preflight passed; no weights updated.

Expected: ~12 min/epoch (frontend cost equals baseline), 10 epochs max, early stop patience 3.

## Epoch results (summarised from train.log)

| Epoch | Train loss | Val loss | ACC | F1 | EER | minDCF | Best? |
|---|---|---|---|---|---|---|---|
| 1 | 0.5848 | 0.5120 | 0.7352 | 0.7312 | 0.2375 | 0.7379 | yes |
| 2 | 0.4168 | 0.3484 | 0.8369 | 0.8287 | 0.1626 | 0.7291 | yes |
| 3 | 0.3522 | 0.3159 | 0.8602 | 0.8546 | 0.1294 | 0.6613 | yes |
| 4 | 0.3131 | 0.2603 | 0.8843 | 0.8773 | 0.1161 | 0.5984 | yes |
| 5 | 0.2823 | 0.2759 | 0.8721 | 0.8520 | **0.1088** | **0.5517** | yes |
| 6 | running (batch ~1650/2103) | | | | | | |

Baseline val EER at epoch 10 was 0.2459. Candidate 1 is already at 0.1088 by epoch 5
and still improving; minDCF has dropped from 0.9282 to 0.5517.

### Live training log

- 00:14:13 epoch 1 batch 250: avg loss 0.9012 (lr 0.000100)
- 00:14:13 epoch 1 batch 500: avg loss 0.7828 (lr 0.000100)
- 00:14:13 epoch 1 batch 750: avg loss 0.7196 (lr 0.000100)
- 00:14:13 epoch 1 batch 1000: avg loss 0.6766 (lr 0.000100)
- 00:14:13 epoch 1 batch 1250: avg loss 0.6486 (lr 0.000100)
- 00:14:13 epoch 1 batch 1500: avg loss 0.6251 (lr 0.000100)
- 00:14:13 epoch 1 batch 1750: avg loss 0.6066 (lr 0.000100)
- 00:14:13 epoch 1 batch 2000: avg loss 0.5921 (lr 0.000100)

**Epoch 1**
- 00:14:13 train loss: 0.5848
- 00:14:13 validation (epoch 1):
  - 00:14:13 loss: 0.5120, ACC: 0.7352, F1_SCORE: 0.7312, EER: 0.2375, minDCF: 0.7379
  - 00:14:13 saved new best checkpoint
- 00:14:13 epoch 2 batch 250: avg loss 0.4373 (lr 0.000100)
- 00:14:13 epoch 2 batch 500: avg loss 0.4394 (lr 0.000100)
- 00:14:13 epoch 2 batch 750: avg loss 0.4375 (lr 0.000100)
- 00:14:13 epoch 2 batch 1000: avg loss 0.4375 (lr 0.000100)
- 00:14:13 epoch 2 batch 1250: avg loss 0.4310 (lr 0.000100)
- 00:14:13 epoch 2 batch 1500: avg loss 0.4293 (lr 0.000100)
- 00:14:13 epoch 2 batch 1750: avg loss 0.4237 (lr 0.000100)
- 00:14:13 epoch 2 batch 2000: avg loss 0.4176 (lr 0.000100)

**Epoch 2**
- 00:14:13 train loss: 0.4168
- 00:14:13 validation (epoch 2):
  - 00:14:13 loss: 0.3484, ACC: 0.8369, F1_SCORE: 0.8287, EER: 0.1626, minDCF: 0.7291
  - 00:14:13 saved new best checkpoint
- 00:14:13 epoch 3 batch 250: avg loss 0.3757 (lr 0.000100)
- 00:14:13 epoch 3 batch 500: avg loss 0.3734 (lr 0.000100)
- 00:14:13 epoch 3 batch 750: avg loss 0.3659 (lr 0.000100)
- 00:14:13 epoch 3 batch 1000: avg loss 0.3597 (lr 0.000100)
- 00:14:13 epoch 3 batch 1250: avg loss 0.3610 (lr 0.000100)
- 00:14:13 epoch 3 batch 1500: avg loss 0.3568 (lr 0.000100)
- 00:14:13 epoch 3 batch 1750: avg loss 0.3559 (lr 0.000100)
- 00:14:13 epoch 3 batch 2000: avg loss 0.3545 (lr 0.000100)

**Epoch 3**
- 00:14:13 train loss: 0.3522
- 00:14:13 validation (epoch 3):
  - 00:14:13 loss: 0.3159, ACC: 0.8602, F1_SCORE: 0.8546, EER: 0.1294, minDCF: 0.6613
  - 00:14:13 saved new best checkpoint
- 00:14:13 epoch 4 batch 250: avg loss 0.3065 (lr 0.000100)
- 00:14:13 epoch 4 batch 500: avg loss 0.3090 (lr 0.000100)
- 00:14:13 epoch 4 batch 750: avg loss 0.3147 (lr 0.000100)
- 00:14:13 epoch 4 batch 1000: avg loss 0.3128 (lr 0.000100)
- 00:14:13 epoch 4 batch 1250: avg loss 0.3131 (lr 0.000100)
- 00:14:13 epoch 4 batch 1500: avg loss 0.3122 (lr 0.000100)
- 00:14:13 epoch 4 batch 1750: avg loss 0.3125 (lr 0.000100)
- 00:14:13 epoch 4 batch 2000: avg loss 0.3135 (lr 0.000100)

**Epoch 4**
- 00:14:13 train loss: 0.3131
- 00:14:13 validation (epoch 4):
  - 00:14:13 loss: 0.2603, ACC: 0.8843, F1_SCORE: 0.8773, EER: 0.1161, minDCF: 0.5984
  - 00:14:13 saved new best checkpoint
- 00:14:13 epoch 5 batch 250: avg loss 0.2804 (lr 0.000100)
- 00:14:13 epoch 5 batch 500: avg loss 0.2790 (lr 0.000100)
- 00:14:13 epoch 5 batch 750: avg loss 0.2810 (lr 0.000100)
- 00:14:13 epoch 5 batch 1000: avg loss 0.2815 (lr 0.000100)
- 00:14:13 epoch 5 batch 1250: avg loss 0.2801 (lr 0.000100)
- 00:14:13 epoch 5 batch 1500: avg loss 0.2815 (lr 0.000100)
- 00:14:13 epoch 5 batch 1750: avg loss 0.2811 (lr 0.000100)
- 00:14:13 epoch 5 batch 2000: avg loss 0.2807 (lr 0.000100)

**Epoch 5**
- 00:14:13 train loss: 0.2823
- 00:14:13 validation (epoch 5):
  - 00:14:13 loss: 0.2759, ACC: 0.8721, F1_SCORE: 0.8520, EER: 0.1088, minDCF: 0.5517
  - 00:14:13 saved new best checkpoint
- 00:14:13 epoch 6 batch 250: avg loss 0.2471 (lr 0.000100)
- 00:14:13 epoch 6 batch 500: avg loss 0.2468 (lr 0.000100)
- 00:14:13 epoch 6 batch 750: avg loss 0.2553 (lr 0.000100)
- 00:14:13 epoch 6 batch 1000: avg loss 0.2587 (lr 0.000100)
- 00:14:13 epoch 6 batch 1250: avg loss 0.2589 (lr 0.000100)
- 00:14:13 epoch 6 batch 1500: avg loss 0.2615 (lr 0.000100)
- 00:14:13 epoch 6 batch 1750: avg loss 0.2626 (lr 0.000100)
- 00:15:13 epoch 6 batch 2000: avg loss 0.2629 (lr 0.000100)

**Epoch 6**
- 00:15:43 train loss: 0.2629
- 00:17:13 validation (epoch 6):
  - 00:17:13 loss: 0.3805, ACC: 0.8518, F1_SCORE: 0.8242, EER: 0.1086, minDCF: 0.5111
  - 00:17:13 saved new best checkpoint
- 00:18:28 epoch 7 batch 250: avg loss 0.2410 (lr 0.000100)
- 00:19:58 epoch 7 batch 500: avg loss 0.2465 (lr 0.000100)
- 00:21:13 epoch 7 batch 750: avg loss 0.2503 (lr 0.000100)
- 00:22:28 epoch 7 batch 1000: avg loss 0.2463 (lr 0.000100)
- 00:23:58 epoch 7 batch 1250: avg loss 0.2439 (lr 0.000100)
- 00:24:13 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_AASIST_E10_20261125_225946/train.log)
- 00:25:13 epoch 7 batch 1500: avg loss 0.2398 (lr 0.000100)
- 00:26:43 epoch 7 batch 1750: avg loss 0.2398 (lr 0.000100)
- 00:27:58 epoch 7 batch 2000: avg loss 0.2411 (lr 0.000100)

**Epoch 7**
- 00:28:28 train loss: 0.2408
- 00:29:58 validation (epoch 7):
  - 00:29:58 loss: 0.2502, ACC: 0.8852, F1_SCORE: 0.8690, EER: 0.0942, minDCF: 0.4771
  - 00:29:58 saved new best checkpoint
- 00:31:13 epoch 8 batch 250: avg loss 0.2362 (lr 0.000100)
- 00:32:43 epoch 8 batch 500: avg loss 0.2302 (lr 0.000100)
- 00:33:58 epoch 8 batch 750: avg loss 0.2223 (lr 0.000100)
- 00:34:13 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_AASIST_E10_20261125_225946/train.log)
- 00:35:28 epoch 8 batch 1000: avg loss 0.2273 (lr 0.000100)
- 00:36:43 epoch 8 batch 1250: avg loss 0.2240 (lr 0.000100)
- 00:37:58 epoch 8 batch 1500: avg loss 0.2242 (lr 0.000100)
- 00:39:28 epoch 8 batch 1750: avg loss 0.2247 (lr 0.000100)
- 00:40:43 epoch 8 batch 2000: avg loss 0.2254 (lr 0.000100)

**Epoch 8**
- 00:41:28 train loss: 0.2249
- 00:42:43 validation (epoch 8):
  - 00:42:43 loss: 0.2174, ACC: 0.9092, F1_SCORE: 0.9017, EER: 0.0992, minDCF: 0.5134
- 00:43:58 epoch 9 batch 250: avg loss 0.2120 (lr 0.000100)
- 00:44:13 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_AASIST_E10_20261125_225946/train.log)
- 00:45:28 epoch 9 batch 500: avg loss 0.1967 (lr 0.000100)
- 00:46:43 epoch 9 batch 750: avg loss 0.2040 (lr 0.000100)
- 00:48:13 epoch 9 batch 1000: avg loss 0.2029 (lr 0.000100)
- 00:49:28 epoch 9 batch 1250: avg loss 0.2039 (lr 0.000100)
- 00:50:43 epoch 9 batch 1500: avg loss 0.2076 (lr 0.000100)
- 00:52:13 epoch 9 batch 1750: avg loss 0.2097 (lr 0.000100)
- 00:53:28 epoch 9 batch 2000: avg loss 0.2111 (lr 0.000100)

**Epoch 9**
- 00:54:13 train loss: 0.2105
- 00:54:13 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_AASIST_E10_20261125_225946/train.log)
- 00:55:28 validation (epoch 9):
  - 00:55:28 loss: 0.2236, ACC: 0.9012, F1_SCORE: 0.8945, EER: 0.0997, minDCF: 0.4996
- 00:56:43 epoch 10 batch 250: avg loss 0.1864 (lr 0.000100)
- 00:58:13 epoch 10 batch 500: avg loss 0.1854 (lr 0.000100)
- 00:59:28 epoch 10 batch 750: avg loss 0.1913 (lr 0.000100)
- 01:00:58 epoch 10 batch 1000: avg loss 0.1876 (lr 0.000100)
- 01:02:13 epoch 10 batch 1250: avg loss 0.1946 (lr 0.000100)
- 01:03:28 epoch 10 batch 1500: avg loss 0.1985 (lr 0.000100)
- 01:04:13 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_WavLM_Base_AASIST_E10_20261125_225946/train.log)
- 01:04:58 epoch 10 batch 1750: avg loss 0.1995 (lr 0.000100)
- 01:06:13 epoch 10 batch 2000: avg loss 0.1988 (lr 0.000100)

**Epoch 10**
- 01:06:58 train loss: 0.1994
- 01:08:13 validation (epoch 10):
  - 01:08:13 loss: 0.3125, ACC: 0.8715, F1_SCORE: 0.8679, EER: 0.0948, minDCF: 0.4678
- 01:08:28 training process finished

## Final results — best checkpoint is epoch 7

Early stopping: val EER improved through epoch 7, then epochs 8–10 failed to beat 0.0942
(counter 1/3, 2/3, 3/3) → training stopped at epoch 10. Epoch 10 val loss rose to 0.3125
while train loss kept falling to 0.1994, the expected overfitting signature.

| Epoch | Train loss | Val loss | ACC | F1 | EER | minDCF |
|---|---|---|---|---|---|---|
| 1 | 0.5848 | 0.5120 | 0.7352 | 0.7312 | 0.2375 | 0.7379 |
| 2 | 0.4168 | 0.3484 | 0.8369 | 0.8287 | 0.1626 | 0.7291 |
| 3 | 0.3522 | 0.3159 | 0.8602 | 0.8546 | 0.1294 | 0.6613 |
| 4 | 0.3131 | 0.2603 | 0.8843 | 0.8773 | 0.1161 | 0.5984 |
| 5 | 0.2823 | 0.2759 | 0.8721 | 0.8520 | 0.1088 | 0.5517 |
| 6 | 0.2629 | 0.3805 | 0.8518 | 0.8242 | 0.1086 | 0.5111 |
| 7 | 0.2408 | 0.2502 | 0.8852 | 0.8690 | **0.0942** | **0.4771** |
| 8 | 0.2249 | 0.2174 | 0.9092 | 0.9017 | 0.0992 | 0.5134 |
| 9 | 0.2105 | 0.2236 | 0.9012 | 0.8945 | 0.0997 | 0.4996 |
| 10 | 0.1994 | 0.3125 | 0.8715 | 0.8679 | 0.0948 | 0.4678 |

### Validation of best_model.pth (epoch 7)

| Mode | EER | ACC | F1 | minDCF | loss |
|---|---|---|---|---|---|
| single-crop | 0.0942 | 0.8852 | 0.8690 | 0.4771 | 0.2502 |
| multi-crop | **0.0822** | 0.8874 | 0.8705 | **0.4260** | 0.2425 |

### Held-out test (best_model.pth, epoch 7)

| Metric | Baseline (w2v2 + Nes2Net) | Candidate 1 (WavLM + AASIST) | Δ |
|---|---|---|---|
| EER | 0.2399 | **0.0961** | **−14.38 pp** |
| ACC | 0.7662 | **0.8934** | +12.72 pp |
| F1 | 0.7469 | **0.8794** | +13.25 pp |
| minDCF | 0.8977 | **0.5044** | −0.3933 |
| loss | 0.5100 | **0.2473** | −0.2627 |

Test EER (0.0961) is essentially equal to val single-crop EER (0.0942), so the checkpoint
generalises and model selection did not overfit val.

### 5% operating point (in-sample diagnostic)

| Split / mode | threshold | spoof accepted | genuine rejected |
|---|---|---|---|
| val single | −0.7682 | 142 / 2,858 (4.97%) | 283 / 1,655 (17.1%) |
| val multi | −1.2213 | 142 / 2,858 (4.97%) | 212 / 1,655 (12.8%) |
| test | −0.8419 | 141 / 2,831 (4.98%) | 253 / 1,655 (15.3%) |

Baseline test rejected 61.9% of genuine speakers at the same 5% FAR; this is 15.3%.

### Verdict

Decision gate 1 met: candidate 1 beats the baseline by 14.4 pp EER on test. New reference
is `outputs/ODSS_WavLM_Base_AASIST_E10_20261125_225946` (epoch 7 checkpoint).
Next attribution runs: candidate 2 (wav2vec2 + AASIST) and candidate 3 (WavLM + Nes2Net).

Artifacts:
- `best_model.pth` (epoch 7, step 14,721, best val EER 0.0942)
- `val_singlecrop_20261126_010817_313111/`, `val_multicrop_20261126_010942_838224/`
- `test_singlecrop_20261126_011145_537342/` (results.json, predictions, operating point)
- `results/metrics_epoch*/`, `plots/`, `train.log`, `config.yaml`
