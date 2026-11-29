# Results summary

Generated from each run's `results.json` and `operating_point_5pct.json`.
EER/minDCF: lower is better. FRR at 5% FAR on the test split.

| role | model | best_epoch | val_eer_single | val_eer_multi | test_eer | test_mindcf | test_acc | frr_5far_pct |
|---|---|---|---|---|---|---|---|---|
| baseline (epochs 1-9) | w2v2-base + Nes2Net | 9 | — | — | 0.25745 | 0.93271 | 0.74833 | 64.47 |
| baseline | w2v2-base + Nes2Net | 10 | 0.24595 | 0.22714 | 0.23986 | 0.89774 | 0.76616 | 61.93 |
| candidate 1 | WavLM-base + AASIST | 7 | 0.09419 | 0.0822 | 0.09608 | 0.50442 | 0.89345 | 15.29 |
| candidate 2 (best SSL) | w2v2-base + AASIST | 9 | 0.07733 | 0.06534 | 0.07377 | 0.4041 | 0.93067 | 10.21 |
| candidate 3 | WavLM-base + Nes2Net | 10 | 0.16618 | 0.15224 | 0.16382 | 0.67803 | 0.83081 | 32.93 |
| candidate 3b | WavLM-base + Nes2Net | 15 | 0.15045 | 0.12986 | 0.14981 | 0.68245 | 0.86224 | 29.85 |
| exploratory 6b | phase_mfcc + SE-ResNet | 9 | 0.00973 | 0.00956 | 0.00847 | 0.04274 | 0.99198 | 0.0 |
| exploratory 6a | phase_mfcc (mag) + SE-ResNet | 5 | 0.01442 | 0.01086 | 0.01318 | 0.07383 | 0.9737 | 0.18 |
| LOSO: FastPitch held out | phase_mfcc + SE-ResNet | 4 | 0.02779 | 0.01208 | 0.09856 | 0.48597 | 0.74355 | 20.54 |
| LOSO: VITS held out | phase_mfcc + SE-ResNet | 4 | 0.00348 | 0.00593 | 0.17946 | 0.75166 | 0.55408 | 47.55 |

## Run directories

- `ODSS_Epoch9_Control_BS10_LR3e5_20261125_073819` — baseline (epochs 1-9): pre-epoch-10 baseline training
- `ODSS_Colab_Epoch10_Control_20261125_215922` — baseline: epoch 10 resumed from epoch 9
- `ODSS_WavLM_Base_AASIST_E10_20261125_225946` — candidate 1: frontend+backend change
- `ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557` — candidate 2 (best SSL): backend isolated; best defensible model
- `ODSS_WavLM_Base_Nes2Net_E10_20261128_121045` — candidate 3: frontend isolated at baseline backend
- `ODSS_WavLM_Base_Nes2Net_E15_Cont_20261129_001720` — candidate 3b: 5-epoch continuation
- `ODSS_PhaseMFCC_SEResNet_Phase_E12_20261129_014717` — exploratory 6b: phase-aware; cross-vocoder 9.86/17.95
- `ODSS_PhaseMFCC_SEResNet_Mag_E12_20261129_020218` — exploratory 6a: magnitude-only control
- `ODSS_PhaseMFCC_SEResNet_LOSO_heldout_fastpitch_E12_20261129_022204` — LOSO: FastPitch held out: trained natural+VITS; tested natural+FastPitch
- `ODSS_PhaseMFCC_SEResNet_LOSO_heldout_vits_E12_20261129_022839` — LOSO: VITS held out: trained natural+FastPitch; tested natural+VITS
