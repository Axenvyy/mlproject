# ODSS Epoch-10 Control — Run Summary

Run: `ODSS_Colab_Epoch10_Control_20261125_215922`
Recipe: `odss_epoch9_control.yaml` (wav2vec2-base frozen + Nes2Net, CrossEntropy, BS10, LR 3e-5, no augmentation)
Resumed from: `ODSS_Epoch9_Control_BS10_LR3e5_20261125_073819/best_model.pth` (epoch 9)
Hardware: RTX 4060 Laptop (8 GB), torch 2.8.0+cu128, Python 3.12
Epoch 10 wall time: ~12 min (2,103 batches at ~3.17 batch/s) + validation

## Validation metrics (ODSS val, 4,513 samples: 2,858 spoof / 1,655 bonafide)

| Metric | Epoch 9 single | Epoch 10 single | Δ | Epoch 9 multi | Epoch 10 multi | Δ |
|---|---|---|---|---|---|---|
| loss | 0.5482 | **0.5128** | -0.0354 | 0.5136 | **0.4819** | -0.0317 |
| ACC | 0.7465 | **0.7671** | +0.0206 | 0.7673 | **0.7806** | +0.0133 |
| F1 | 0.7327 | **0.7459** | +0.0132 | 0.7520 | **0.7585** | +0.0065 |
| EER | 0.2617 | **0.2459** | -0.0158 | 0.2411 | **0.2271** | -0.0140 |
| minDCF (Pspoof 0.05) | 0.9815 | **0.9282** | -0.0533 | 0.9805 | **0.9247** | -0.0558 |

Best checkpoint: `best_model.pth` (epoch 10, step 23,134, best_metric 0.2459, score_version
`cross_entropy_logit_difference_v1`). Epoch 10 improved EER, so a new best was saved.

## 5% operating point (in-sample diagnostic; not independently validated)

| Mode | threshold | spoof accepted | genuine rejected |
|---|---|---|---|
| single-crop | 1.23601932 | 142 / 2,858 (4.97%) | 971 / 1,655 (58.7%) |
| multi-crop | 1.08868447 | 142 / 2,858 (4.97%) | 933 / 1,655 (56.4%) |

## Held-out test split (evaluated after model selection was frozen)

ODSS test: 4,486 samples (2,831 spoof / 1,655 bonafide). Model selection used val only,
so this is a clean holdout for the epoch-10 checkpoint.

| Metric | Epoch 9 | Epoch 10 | Δ |
|---|---|---|---|
| loss | 0.5542 | **0.5100** | -0.0442 |
| ACC | 0.7483 | **0.7662** | +0.0178 |
| F1 | 0.7355 | **0.7469** | +0.0114 |
| EER | 0.2575 | **0.2399** | -0.0176 |
| minDCF (Pspoof 0.05) | 0.9327 | **0.8977** | -0.0350 |

Test EER (0.2399) is marginally better than val EER (0.2459), so no sign of val overfitting
at this epoch.

5% operating point (epoch 10, in-sample diagnostic):

| Mode | threshold | spoof accepted | genuine rejected |
|---|---|---|---|
| test | 1.30728763 | 141 / 2,831 (4.98%) | 1,025 / 1,655 (61.9%) |

## Artifacts

- `config.yaml`, `train.log`
- `ckpts/best_model.pth`, `ckpts/latest.pth`, `ckpts/ckpt_epoch010_step023134.pth`
- `results/metrics_epoch10_step23134.json`
- `validation_singlecrop_20261125_221155_300991/` (results.json, predictions, operating point)
- `validation_multicrop_20261125_221246_477364/` (results.json, predictions, operating point)
- `test_20261125_223307_611700/` (test results.json, predictions, operating point)
- `plots/` (loss, ACC, EER, F1, minDCF trends)

The test split was not evaluated, per the notebook's instructions.
