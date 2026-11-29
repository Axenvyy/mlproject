# Handover — ODSS Deepfake Detection with DeepFense

Status: **work complete, no training running** (29 November 2026)
Audience: whoever picks this up next, on a different machine.

---

## 1. What this project did

We built a controlled study of **frozen self-supervised speech transformers for audio
deepfake detection**, using DeepFense's modular frontend/backend framework on the ODSS
dataset. Ten run directories were produced: a baseline trained in two stages, four models in
a 2×2 frontend × backend matrix, a 15-epoch continuation, two handcrafted-frontend models, and
two cross-vocoder runs. Two reports were written, plus a detailed audit of why the
handcrafted branch's near-perfect score did not generalise.

The work is finished. The most useful next experiment is identified in §9.

## 2. Findings you can rely on

| Finding | Evidence |
|---|---|
| **The backend dominates.** Nes2Net → AASIST cuts test EER by 16.6 pp at wav2vec2 and 6.8 pp at WavLM. | `docs/RESULTS_SUMMARY.md`, 2×2 table |
| **The best defensible model is wav2vec2-base + AASIST: 7.38 % test EER, 0.4041 minDCF, 10.2 % FRR at 5 % FAR.** | cand 2 run directory, `docs/PROGRESS_wav2vec2_base_aasist.md` |
| **The frontend effect is backend-dependent**: WavLM is 7.6 pp better at Nes2Net, 2.2 pp worse at AASIST. | 2×2 matrix |
| **The 0.85 % handcrafted result is a vocoder shortcut, not general detection.** Same test rows degrade to 9.86 % (held-out FastPitch) and 17.95 % (held-out VITS); FRR at 5 % FAR rises to 20.5 % / 47.6 %. | `docs/PROGRESS_artifact_analysis.md`, `docs/PROGRESS_loso_generalization.md` |
| **No data leakage exists.** IDs and filenames are disjoint across splits; no format, duration or metadata shortcut. The problem is a dataset-specific spectral cue. | audit table in the artifacts doc |

The two-sentence version: *freeze an SSL encoder, invest in the backend, and never trust a
near-perfect EER until you have held out an entire vocoder.*

## 3. Timeline

| Date | Run | What it established |
|---|---|---|
| 25 Nov | Baseline, epochs 1–9 | Frozen wav2vec2 + Nes2Net is weak: 25.7 % EER |
| 25 Nov | Baseline epoch 10 (resumed) | 23.99 % EER; usable reference point |
| 25–26 Nov | Candidate 1: WavLM + AASIST | 9.61 % EER; early-stopped at epoch 10, best epoch 7 |
| 26–27 Nov | Candidate 2: wav2vec2 + AASIST | **7.38 % EER**; best SSL model |
| 28 Nov | Candidate 3: WavLM + Nes2Net | 16.38 % EER; still improving at epoch 10 |
| 29 Nov | Candidate 3b: +5 epochs | 14.98 % EER; gains decelerating |
| 29 Nov | Exploratory 6a/6b: phase_mfcc + SE-ResNet | 1.32 % / 0.85 % EER — suspiciously perfect |
| 29 Nov | LOSO: FastPitch / VITS held out | 9.86 % / 17.95 % EER — the 0.85 % does not transfer |
| 29 Nov | Reports + manifest | Two reports, figures, handover |

## 4. What to transfer

### 4.1 Minimal bundle — understanding and reproduction (~3 MB)

```
docs/                                  all reports, progress logs, figures, tools
experiments/*.yaml                     8 experiment configurations
experiments/loso/*.parquet             6 derived cross-vocoder splits
metadata/odss_{train,val,test}.parquet 3 metadata tables (521 KB)
code/deepfense/models/frontends/phase_mfcc.py
code/deepfense/models/backends/se_resnet.py
code/deepfense/models/frontends/__init__.py
code/deepfense/models/backends/__init__.py
scripts/                               run_experiment.py, watch_progress.py,
                                       diag_artifacts.py, diag_bands.py,
                                       run_phase_mfcc.sh, run_loso.sh
```

This is enough to read the reports, understand every number, and re-run any configuration
once the audio is available. It is the recommended default.

### 4.2 Standard bundle — minimal + the two models that matter (~405 MB)

Add:

```
outputs/ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557/best_model.pth   (366 MB, cand 2)
outputs/ODSS_PhaseMFCC_SEResNet_Phase_E12_20261129_014717/best_model.pth (35 MB, 6b)
```

A pre-built version of this tier is in `best_checkpoints/` (2.0 GB, nine renamed
checkpoints plus a README, CSV index and SHA-256 sums). The two that matter most are the best
defensible model and the instructive artifact case. Both are self-describing: `best_model.pth` contains `model_state`, `optimizer_state`, `epoch`,
`step`, `best_metric` and `score_version`, and the matching `config.yaml` sits beside it.

### 4.3 Full bundle — everything (~17 GB)

All ten run directories, including rolling checkpoints, per-epoch metrics, plots and
per-utterance predictions. Necessary only if you want to resume training exactly or
re-derive the figures from raw predictions.

A ready-made minimal archive is provided as
`DeepFenseODSS_Handover_v1.tar.gz` (created alongside this document). To build it yourself:

```bash
tar czf DeepFenseODSS_Handover_v1.tar.gz \
  README.md docs experiments code scripts metadata
```

### 4.4 Complete bundle — runnable without the framework checkout (~22 MB)

`DeepFenseODSS_Handover_v2_complete.tar.gz` (7.4 MB compressed, 23 MB extracted)
adds the pieces v1 does not have:

```
framework/            full DeepFense source snapshot (train.py, test.py, pyproject.toml,
                      deepfense/ with the two new modules already registered)
requirements.txt      exact versions used (torch 2.8.0, transformers 4.57.6, ...)
runs/                 per-run artifacts WITHOUT checkpoints:
                      config.yaml, train.log, results/, plots/, val/test results.json,
                      predictions and operating points (8.8 MB total)
logs/                 runner stdout and diagnostic outputs (8.9 MB)
original/             the original Colab notebook, for provenance
```

It is still missing only the ODSS audio (~20 GB) and the model weights. Add weights with:

```
runs/ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557/best_model.pth   (366 MB)
runs/ODSS_PhaseMFCC_SEResNet_Phase_E12_20261129_014717/best_model.pth (35 MB)
```

## 5. Reading order

1. `docs/HANDOVER.md` — this file.
2. `docs/DeepFense_ODSS_Report.pdf` — the 15-page report. Start here for the narrative.
3. `docs/RESULTS_SUMMARY.md` — every run's numbers in one table, with run-directory names.
4. `docs/REPORT.pdf` — the 23-page technical report, if you want the full audit.
5. `docs/EXPERIMENT_PLAN.md` — the candidate matrix and decision gates.
6. `docs/PROGRESS_*.md` — per-run logs. Read the one matching the run you care about.
7. `docs/PROGRESS_artifact_analysis.md` and `docs/PROGRESS_loso_generalization.md` — the
   shortcut investigation, which is the most reusable part of the project.

## 6. Reproducing

### 6.1 Prerequisites

- Linux, Python 3.12, an NVIDIA GPU with ≥8 GB (the runs used a 4060 Laptop).
- PyTorch 2.8.0 + torchaudio 2.8.0, CUDA 12.8 build.
- ~20 GB disk for the dataset, ~17 GB for full run artifacts.
- The ODSS audio tree at `odss/` and the metadata parquets at
  `metadata-*/metadata/odss_{train,val,test}.parquet`.

### 6.2 Environment

```bash
python3.12 -m venv ~/deepfense-local/venv
~/deepfense-local/venv/bin/pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu128
~/deepfense-local/venv/bin/pip install -e /path/to/source_snapshot
# or, with the complete bundle (exact versions):
~/deepfense-local/venv/bin/pip install -r requirements.txt
```

The original venv was created without `pip`, which is why the command above uses an
explicit `pip` invocation on a fresh environment. Nothing else is pinned; the code uses
`omegaconf`, `torchaudio`, `transformers`, `pandas`, `scikit-learn`, `soundfile` and
`matplotlib`.

### 6.3 Paths to edit first

Every YAML uses **absolute paths**. On a new machine, change:

- `output_dir`
- `data.train.parquet_files`, `data.val.parquet_files`, `data.test.parquet_files`
- `data.*.root_dir` (the directory containing `natural/`, `vits/`, `fastpitch-hifigan/`)

The driver scripts no longer need editing: they read four environment variables and fall
back to the original machine's layout. With the complete bundle:

```bash
export DEEPFENSE_HOME=/path/to/unpacked/handover
export DEEPFENSE_PROJECT=/path/to/unpacked/handover/framework
export ODSS_ROOT=/path/to/ODSS              # contains metadata/ and odss/
export ODSS_METADATA=/path/to/ODSS/metadata
```

`DEEPFENSE_PROJECT` must contain `train.py` and `test.py`; it is the framework root.
(The original machine kept a duplicate tree at `~/deepfense-local/deepfense-project`,
because training imports the local package rather than the editable install.)

### 6.4 Running an experiment

```bash
cd ~/deepfense-local
./venv/bin/python run_experiment.py preflight --config <yaml>     # shapes, params, one step
./venv/bin/python run_experiment.py train     --config <yaml>     # writes a timestamped run dir
./venv/bin/python run_experiment.py eval      --run <run_dir>     # val single + multi-crop
./venv/bin/python run_experiment.py test      --run <run_dir>     # held-out test + 5 % FAR
```

To resume: `train --config <yaml> --resume <run_dir>/best_model.pth` and raise `epochs` in
the YAML. This is how candidate 3b was produced.

Artifact diagnostics:

```bash
./venv/bin/python diag_artifacts.py --config <yaml> --checkpoint <ckpt> \
    --conditions clean,lp8k,lp4k,noise10,noise0,gain_m20 \
    --occlusions band0_16,band16_32,band32_48,band48_64,ch_phase,ch_delta,ch_logmel,all_bands
```

## 7. Anatomy of a run directory

```
<run>/
  best_model.pth              best checkpoint by validation EER
  ckpts/                      rolling checkpoint every 500 steps + latest.pth
  config.yaml                 exact config used (authoritative)
  train.log                   full training + validation log
  results/metrics_epoch*.json one JSON per epoch
  plots/trend_*.png           metric curves
  val_singlecrop_*/           results.json, predictions, operating_point_5pct.json
  val_multicrop_*/
  test_singlecrop_*/          the held-out test, evaluated once
```

`results.json` holds `loss, ACC, F1_SCORE, EER, minDCF` per dataset. The prediction file has
`ID_audio, label, score_class0, score_class1`; the score is
`logit(bonafide) − logit(spoof)`.

## 8. Gotchas

1. **Do not quote the 0.85 % as general performance.** It is a within-ODSS, both-vocoders-seen
   result. The cross-vocoder numbers are 9.86 % and 17.95 %.
2. **The 2×2 has different learning rates per backend column** (3e-5 for Nes2Net, 1e-4 for
   AASIST). Frontend contrasts are clean; backend contrasts include the LR change.
3. **Class weights `[0.79, 1.43]`** were tuned for the 63/37 train split. The LOSO subsets are
   closer to balanced, so calibration in those runs is not directly comparable.
4. **`score_version` matters.** Checkpoints record `cross_entropy_logit_difference_v1`; the
   trainer refuses to compare across a different scoring convention.
5. **LOSO evaluation needs its own parquet.** The run's config points at
   `experiments/loso/heldout_*_test.parquet`; evaluating against the default test table will
   fail (correctly) or produce nonsense.
6. **The notebook is not part of the pipeline.** `~/Documents/odss_colab.ipynb` is the
   original Colab notebook; it was not edited. All runs were driven by YAML + scripts, so
   results do not depend on notebook state.
7. **Training is noisy.** Validation-loss spikes are common (e.g. 8.87 at epoch 4 of the
   handcrafted model). Select on EER, not loss.
8. **Single seed.** Differences below ~0.5 pp EER are not established. No seed sweep was run.

## 9. Current state and next step

No training is running. The best checkpoint is candidate 2 at epoch 9.

The single most valuable follow-up is **candidate 2 under the same leave-one-vocoder-out
protocol** that exposed the handcrafted shortcut. It has never been run cross-system, so the
comparison "SSLV vs handcrafted" is currently open in both directions. After that, the
highest-value work is augmentation hardening (noise, band-limit, gain, codec) followed by a
re-run of LOSO. Details and cost estimates are in `docs/REPORT.md` §11 and
`docs/PROGRESS_loso_generalization.md`.

## 10. Run-name index

| Directory | Role |
|---|---|
| `ODSS_Epoch9_Control_BS10_LR3e5_20261125_073819` | baseline, epochs 1–9 |
| `outputs/ODSS_Colab_Epoch10_Control_20261125_215922` | baseline, epoch 10 |
| `outputs/ODSS_WavLM_Base_AASIST_E10_20261125_225946` | candidate 1 |
| `outputs/ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557` | candidate 2 (best SSL) |
| `outputs/ODSS_WavLM_Base_Nes2Net_E10_20261128_121045` | candidate 3 |
| `outputs/ODSS_WavLM_Base_Nes2Net_E15_Cont_20261129_001720` | candidate 3b |
| `outputs/ODSS_PhaseMFCC_SEResNet_Phase_E12_20261129_014717` | exploratory 6b |
| `outputs/ODSS_PhaseMFCC_SEResNet_Mag_E12_20261129_020218` | exploratory 6a |
| `outputs/ODSS_PhaseMFCC_SEResNet_LOSO_heldout_fastpitch_20261129_022204` | LOSO: FastPitch held out |
| `outputs/ODSS_PhaseMFCC_SEResNet_LOSO_heldout_vits_20261129_022839` | LOSO: VITS held out |
