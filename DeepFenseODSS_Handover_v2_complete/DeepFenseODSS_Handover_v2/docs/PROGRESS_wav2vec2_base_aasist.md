# Progress — wav2vec2-base + AASIST (candidate 2)

Started: 2026-11-26
Config: `experiments/wav2vec2_base_aasist_e10.yaml`
Plan: `docs/EXPERIMENT_PLAN.md`

Purpose: hold everything from candidate 1 fixed and swap only the frontend to
`facebook/wav2vec2-base`. Candidate 1 − candidate 2 therefore measures the WavLM effect.

Architecture: `facebook/wav2vec2-base` (frozen, 768-d) → `AASIST` → CrossEntropy
Budget: 10 epochs, BS 10, Adam 1e-4, wd 1e-4, early stop patience 3 on val EER.

## References

| Model | Val EER single | Val EER multi | Test EER | Test minDCF |
|---|---|---|---|---|
| Baseline: w2v2 + Nes2Net (LR 3e-5) | 0.2459 | 0.2271 | 0.2399 | 0.8977 |
| Candidate 1: WavLM + AASIST | 0.0942 | 0.0822 | 0.0961 | 0.5044 |

## Preflight

- GPU: RTX 4060 Laptop, torch 2.8.0+cu128
- Params: total 94,786,186 / **trainable 414,474** (identical backend to candidate 1)
- Train batch (10, 64600) → embeddings (10, 160), loss 1.3535; backward OK
- Val batch (8, 64600) → embeddings (8, 160), loss 0.7351
- Wav2vec2-base weights already cached from the baseline run (no download)

Expected: ~11–12 min/epoch, 10 epochs max, early stop patience 3.

### Live training log

- 23:07:34 epoch 1 batch 250: avg loss 1.0119 (lr 0.000100)
- 23:08:49 epoch 1 batch 500: avg loss 0.8910 (lr 0.000100)
- 23:10:19 epoch 1 batch 750: avg loss 0.8236 (lr 0.000100)
- 23:11:34 epoch 1 batch 1000: avg loss 0.7738 (lr 0.000100)
- 23:13:04 epoch 1 batch 1250: avg loss 0.7352 (lr 0.000100)
- 23:14:19 epoch 1 batch 1500: avg loss 0.7031 (lr 0.000100)
- 23:15:49 epoch 1 batch 1750: avg loss 0.6747 (lr 0.000100)
- 23:16:04 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557/train.log)
- 23:17:04 epoch 1 batch 2000: avg loss 0.6560 (lr 0.000100)

**Epoch 1**
- 23:17:34 train loss: 0.6478
- 23:18:34 validation (epoch 1):
  - 23:18:34 loss: 0.5201, ACC: 0.7554, F1_SCORE: 0.7113, EER: 0.2779, minDCF: 0.8431
  - 23:18:34 saved new best checkpoint
- 23:20:04 epoch 2 batch 250: avg loss 0.4795 (lr 0.000100)
- 23:21:19 epoch 2 batch 500: avg loss 0.4767 (lr 0.000100)
- 23:22:49 epoch 2 batch 750: avg loss 0.4635 (lr 0.000100)
- 23:24:04 epoch 2 batch 1000: avg loss 0.4620 (lr 0.000100)
- 23:25:19 epoch 2 batch 1250: avg loss 0.4532 (lr 0.000100)
- 23:26:04 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557/train.log)
- 23:26:49 epoch 2 batch 1500: avg loss 0.4473 (lr 0.000100)
- 23:28:04 epoch 2 batch 1750: avg loss 0.4426 (lr 0.000100)
- 23:29:34 epoch 2 batch 2000: avg loss 0.4374 (lr 0.000100)

**Epoch 2**
- 23:30:04 train loss: 0.4349
- 23:30:49 validation (epoch 2):
  - 23:30:49 loss: 0.4765, ACC: 0.7791, F1_SCORE: 0.7224, EER: 0.1800, minDCF: 0.8226
  - 23:30:49 saved new best checkpoint
- 23:32:19 epoch 3 batch 250: avg loss 0.3806 (lr 0.000100)
- 23:33:34 epoch 3 batch 500: avg loss 0.3996 (lr 0.000100)
- 23:35:04 epoch 3 batch 750: avg loss 0.3863 (lr 0.000100)
- 23:36:04 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557/train.log)
- 23:36:19 epoch 3 batch 1000: avg loss 0.3785 (lr 0.000100)
- 23:37:49 epoch 3 batch 1250: avg loss 0.3771 (lr 0.000100)
- 23:39:04 epoch 3 batch 1500: avg loss 0.3697 (lr 0.000100)
- 23:40:34 epoch 3 batch 1750: avg loss 0.3682 (lr 0.000100)
- 23:41:49 epoch 3 batch 2000: avg loss 0.3640 (lr 0.000100)

**Epoch 3**
- 23:42:19 train loss: 0.3612
- 23:43:04 validation (epoch 3):
  - 23:43:04 loss: 0.7829, ACC: 0.7029, F1_SCORE: 0.5654, EER: 0.1516, minDCF: 0.7963
  - 23:43:04 saved new best checkpoint
- 23:44:34 epoch 4 batch 250: avg loss 0.3156 (lr 0.000100)
- 23:46:04 epoch 4 batch 500: avg loss 0.3148 (lr 0.000100)
- 23:46:04 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557/train.log)
- 23:47:19 epoch 4 batch 750: avg loss 0.3191 (lr 0.000100)
- 23:48:34 epoch 4 batch 1000: avg loss 0.3122 (lr 0.000100)
- 23:50:04 epoch 4 batch 1250: avg loss 0.3098 (lr 0.000100)
- 23:51:19 epoch 4 batch 1500: avg loss 0.3094 (lr 0.000100)
- 23:52:49 epoch 4 batch 1750: avg loss 0.3084 (lr 0.000100)
- 23:54:04 epoch 4 batch 2000: avg loss 0.3077 (lr 0.000100)

**Epoch 4**
- 23:54:49 train loss: 0.3070
- 23:55:34 validation (epoch 4):
  - 23:55:34 loss: 0.2617, ACC: 0.8879, F1_SCORE: 0.8725, EER: 0.0986, minDCF: 0.5422
  - 23:55:34 saved new best checkpoint
- 23:56:04 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557/train.log)
- 23:56:49 epoch 5 batch 250: avg loss 0.2859 (lr 0.000100)
- 23:58:19 epoch 5 batch 500: avg loss 0.2840 (lr 0.000100)
- 23:59:34 epoch 5 batch 750: avg loss 0.2879 (lr 0.000100)
- 00:01:04 epoch 5 batch 1000: avg loss 0.2886 (lr 0.000100)
- 00:02:19 epoch 5 batch 1250: avg loss 0.2873 (lr 0.000100)
- 00:03:49 epoch 5 batch 1500: avg loss 0.2841 (lr 0.000100)
- 00:05:04 epoch 5 batch 1750: avg loss 0.2828 (lr 0.000100)
- 00:06:04 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557/train.log)
- 00:06:34 epoch 5 batch 2000: avg loss 0.2803 (lr 0.000100)

**Epoch 5**
- 00:07:04 train loss: 0.2827
- 00:07:49 validation (epoch 5):
  - 00:07:49 loss: 0.2691, ACC: 0.8768, F1_SCORE: 0.8581, EER: 0.0948, minDCF: 0.5478
  - 00:07:49 saved new best checkpoint
- 00:09:19 epoch 6 batch 250: avg loss 0.2712 (lr 0.000100)
- 00:10:34 epoch 6 batch 500: avg loss 0.2631 (lr 0.000100)
- 00:11:49 epoch 6 batch 750: avg loss 0.2578 (lr 0.000100)
- 00:13:19 epoch 6 batch 1000: avg loss 0.2595 (lr 0.000100)
- 00:14:34 epoch 6 batch 1250: avg loss 0.2588 (lr 0.000100)
- 00:16:04 epoch 6 batch 1500: avg loss 0.2603 (lr 0.000100)
- 00:16:04 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557/train.log)
- 00:17:19 epoch 6 batch 1750: avg loss 0.2587 (lr 0.000100)
- 00:18:49 epoch 6 batch 2000: avg loss 0.2549 (lr 0.000100)

**Epoch 6**
- 00:19:19 train loss: 0.2578
- 00:20:04 validation (epoch 6):
  - 00:20:04 loss: 0.5558, ACC: 0.7523, F1_SCORE: 0.7520, EER: 0.1130, minDCF: 0.6064
- 00:21:34 epoch 7 batch 250: avg loss 0.2559 (lr 0.000100)
- 00:22:49 epoch 7 batch 500: avg loss 0.2516 (lr 0.000100)
- 00:24:19 epoch 7 batch 750: avg loss 0.2541 (lr 0.000100)
- 00:25:34 epoch 7 batch 1000: avg loss 0.2458 (lr 0.000100)
- 00:26:04 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557/train.log)
- 00:27:04 epoch 7 batch 1250: avg loss 0.2455 (lr 0.000100)
- 00:28:19 epoch 7 batch 1500: avg loss 0.2427 (lr 0.000100)
- 00:29:34 epoch 7 batch 1750: avg loss 0.2384 (lr 0.000100)
- 00:31:04 epoch 7 batch 2000: avg loss 0.2375 (lr 0.000100)

**Epoch 7**
- 00:31:34 train loss: 0.2374
- 00:32:19 validation (epoch 7):
  - 00:32:19 loss: 0.2125, ACC: 0.9114, F1_SCORE: 0.9026, EER: 0.0900, minDCF: 0.5153
  - 00:32:19 saved new best checkpoint
- 00:33:49 epoch 8 batch 250: avg loss 0.2273 (lr 0.000100)
- 00:35:04 epoch 8 batch 500: avg loss 0.2240 (lr 0.000100)
- 00:36:04 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557/train.log)
- 00:36:34 epoch 8 batch 750: avg loss 0.2223 (lr 0.000100)
- 00:37:49 epoch 8 batch 1000: avg loss 0.2246 (lr 0.000100)
- 00:39:19 epoch 8 batch 1250: avg loss 0.2247 (lr 0.000100)
- 00:40:34 epoch 8 batch 1500: avg loss 0.2233 (lr 0.000100)
- 00:42:04 epoch 8 batch 1750: avg loss 0.2229 (lr 0.000100)
- 00:43:19 epoch 8 batch 2000: avg loss 0.2228 (lr 0.000100)

**Epoch 8**
- 00:43:49 train loss: 0.2221
- 00:44:34 validation (epoch 8):
  - 00:44:34 loss: 0.5344, ACC: 0.7616, F1_SCORE: 0.7613, EER: 0.0822, minDCF: 0.4888
  - 00:44:34 saved new best checkpoint
- 00:46:04 epoch 9 batch 250: avg loss 0.2162 (lr 0.000100)
- 00:46:04 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557/train.log)
- 00:47:19 epoch 9 batch 500: avg loss 0.2041 (lr 0.000100)
- 00:48:49 epoch 9 batch 750: avg loss 0.2081 (lr 0.000100)
- 00:50:04 epoch 9 batch 1000: avg loss 0.2067 (lr 0.000100)
- 00:51:34 epoch 9 batch 1250: avg loss 0.2061 (lr 0.000100)
- 00:52:49 epoch 9 batch 1500: avg loss 0.2061 (lr 0.000100)
- 00:54:19 epoch 9 batch 1750: avg loss 0.2066 (lr 0.000100)
- 00:55:34 epoch 9 batch 2000: avg loss 0.2077 (lr 0.000100)

**Epoch 9**
- 00:56:04 train loss: 0.2061
- 00:56:04 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557/train.log)
- 00:56:49 validation (epoch 9):
  - 00:56:49 loss: 0.1815, ACC: 0.9275, F1_SCORE: 0.9220, EER: 0.0773, minDCF: 0.4696
  - 00:56:49 saved new best checkpoint
- 00:58:19 epoch 10 batch 250: avg loss 0.2060 (lr 0.000100)
- 00:59:34 epoch 10 batch 500: avg loss 0.2077 (lr 0.000100)
- 01:01:04 epoch 10 batch 750: avg loss 0.2139 (lr 0.000100)
- 01:02:19 epoch 10 batch 1000: avg loss 0.2045 (lr 0.000100)
- 01:03:49 epoch 10 batch 1250: avg loss 0.2072 (lr 0.000100)
- 01:05:04 epoch 10 batch 1500: avg loss 0.2071 (lr 0.000100)
- 01:06:04 (still running; log at /home/arch/Documents/DeepFenseODSS/outputs/ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557/train.log)
- 01:06:34 epoch 10 batch 1750: avg loss 0.2067 (lr 0.000100)
- 01:07:49 epoch 10 batch 2000: avg loss 0.2034 (lr 0.000100)

**Epoch 10**
- 01:08:19 train loss: 0.2028
- 01:09:04 validation (epoch 10):
  - 01:09:04 loss: 0.2605, ACC: 0.8990, F1_SCORE: 0.8877, EER: 0.1070, minDCF: 0.6681
- 01:09:34 training process finished

## Final results — best checkpoint is epoch 9

| Epoch | Train loss | Val loss | ACC | F1 | EER | minDCF |
|---|---|---|---|---|---|---|
| 1 | 0.6478 | 0.5201 | 0.7554 | 0.7113 | 0.2779 | 0.8431 |
| 2 | 0.4349 | 0.4765 | 0.7791 | 0.7224 | 0.1800 | 0.8226 |
| 3 | 0.3612 | 0.7829 | 0.7029 | 0.5654 | 0.1516 | 0.7963 |
| 4 | 0.3070 | 0.2617 | 0.8879 | 0.8725 | 0.0986 | 0.5422 |
| 5 | 0.2827 | 0.2691 | 0.8768 | 0.8581 | 0.0948 | 0.5478 |
| 6 | 0.2578 | 0.5558 | 0.7523 | 0.7520 | 0.1130 | 0.6064 |
| 7 | 0.2374 | 0.2125 | 0.9114 | 0.9026 | 0.0900 | 0.5153 |
| 8 | 0.2221 | 0.5344 | 0.7616 | 0.7613 | 0.0822 | 0.4888 |
| 9 | 0.2061 | 0.1815 | 0.9275 | 0.9220 | **0.0773** | **0.4696** |
| 10 | 0.2028 | 0.2605 | 0.8990 | 0.8877 | 0.1070 | 0.6681 |

Best epoch 9 (step 18,927). Epoch 10 regressed (early-stop counter 1/3, but the 10-epoch
budget ran out). Unlike candidate 1, the best epoch here also has the best ACC/F1/loss,
so the checkpoint is internally consistent. Training was noisier than candidate 1: val
loss spiked at epochs 3, 6, 8 and 10, suggesting LR 1e-4 is slightly hot for wav2vec2
features.

### Validation of best_model.pth (epoch 9)

| Mode | EER | ACC | F1 | minDCF | loss |
|---|---|---|---|---|---|
| single-crop | 0.0773 | 0.9275 | 0.9220 | 0.4696 | 0.1815 |
| multi-crop | **0.0653** | 0.9360 | 0.9309 | **0.4082** | 0.1633 |

### Held-out test (epoch 9)

| Metric | Baseline | Cand 1 (WavLM) | Cand 2 (w2v2) |
|---|---|---|---|
| EER | 0.2399 | 0.0961 | **0.0738** |
| ACC | 0.7662 | 0.8934 | **0.9307** |
| F1 | 0.7469 | 0.8794 | **0.9254** |
| minDCF | 0.8977 | 0.5044 | **0.4041** |
| loss | 0.5100 | 0.2473 | **0.1745** |

### 5% operating point (in-sample diagnostic)

| Split / mode | threshold | spoof accepted | genuine rejected |
|---|---|---|---|
| val single | 0.2023 | 142 / 2,858 (4.97%) | 185 / 1,655 (11.2%) |
| val multi | −0.0934 | 142 / 2,858 (4.97%) | 144 / 1,655 (8.7%) |
| test | 0.0241 | 141 / 2,831 (4.98%) | 169 / 1,655 (10.2%) |

### Attribution

Holding backend (AASIST), head, LR, seed, and data fixed:

- WavLM + AASIST: test EER 0.0961, minDCF 0.5044
- wav2vec2 + AASIST: test EER **0.0738**, minDCF **0.4041**

The wav2vec2 frontend is **better by 2.2 pp test EER** in this setup. Combined with the
baseline (w2v2 + Nes2Net, 0.2399), the conclusion is that the **AASIST backend is the
dominant source of the gain** (≈16.6 pp of the 16.6 pp total), not the SSL frontend
choice. WavLM's earlier advantage is not reproduced once the backend is controlled.

New reference: `outputs/ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557` (epoch 9).

Artifacts:
- `best_model.pth` (epoch 9, step 18,927, best val EER 0.0773)
- `val_singlecrop_20261127_010919_336192/`, `val_multicrop_20261127_011009_646473/`
- `test_singlecrop_20261127_011123_752284/` (results.json, predictions, operating point)
- `results/metrics_epoch*/`, `plots/`, `train.log`, `config.yaml`
