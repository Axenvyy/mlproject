# DeepFense Project Journal and Runbook

> **Historical record:** The snapshot and plans below describe earlier local
> work, not the final state of the concluded study. For the later handover
> results and their limitations, see the [ODSS study overview](odss_study.md).

This is the working journal for the ODSS-based DeepFense project. It records
the project goal, decisions, implementation work, verification, open questions,
and the commands needed to reproduce training, testing, and inference.

The paths below match the current Windows workspace and may need updating if
the repository or datasets move. Add a dated entry in the same change whenever
project code, configs, tests, documentation, or experiment status changes.
Keep planned work distinct from implemented work and measured results.

## 2026-11-29: Repository presentation

Added a study overview and navigation for the concluded ODSS work. The original
report, handover bundle, separate framework snapshot, and earlier local
artifacts remain in place. The overview records the study's comparison and
operating-point limitations without changing the historical reports.

## Current project snapshot

**Goal:** Build a small, reproducible audio deepfake-detection experiment on
DeepFense, then evaluate targeted additions without changing the framework's
baseline behavior.

**Current experiment direction:** Compare the same frozen Wav2Vec2-base +
Nes2Net model on the same ODSS train/validation/test splits, with and without
training-only `audiomentations` noise augmentation. The baseline config is the
control; the augmentation config changes only the experiment name and training
augmentation. The controlled comparison has not yet been trained or measured.

All three ODSS experiment configs now save a rolling checkpoint every 500
optimizer updates.

**Additional frontend exploration:** Added a frozen LAION CLAP frontend using
the Transformers implementation and the separate
[`odss_local_clap.yaml`](../deepfense/config/experiments/odss_local_clap.yaml)
ODSS MLP-head config. Its pretrained checkpoint has not yet been downloaded or
trained.

**ODSS data preparation:**

- Metadata and splits: `D:\DeepFenseData\ODSS\odss_train.parquet`,
  `odss_val.parquet`, and `odss_test.parquet`.
- Audio root configured in both experiment files:
  `C:\Users\91991\mlproject\deepfense-framework\downloaded_datasets\odss\odss`.
- Split sizes: 21,026 train, 4,513 validation, and 4,486 test rows. Splits were
  grouped by source `ID` to avoid placing related natural/synthetic utterances
  across multiple splits.
- Labels: `bonafide: 1`, `spoof: 0`.

The Parquet files contain metadata and paths; they do not themselves guarantee
that the corresponding audio is present. The configured audio root and every
path referenced by the Parquet files must remain valid.

## Verified experiment evidence as of 2026-11-24

**Scoring correction:** The historical CrossEntropy metrics in this section
used only the bonafide logit and must not be interpreted as corrected metrics.
See the scoring-correction entry below for the validation comparison.

- The epoch-6 continuation was tested on all 4,486 held-out ODSS examples:
  ACC 0.6248, macro F1 0.6247, EER 0.3214, and minDCF 0.9693.
- The epoch-5 continuation with train batch size 10 and learning rate 0.00003
  was tested on all 4,486 held-out ODSS examples: ACC 0.6636, macro F1
  0.6560, EER 0.3252, and minDCF 0.9756. See the dated entry below.
- The resumed Wav2Vec2 baseline completed epoch 4 and its best checkpoint was
  tested on all 4,486 held-out ODSS examples: ACC 0.6812, macro F1 0.6465,
  EER 0.3558, and minDCF 0.9742. See the dated entry below for the checkpoint,
  command, and score-interpretation caveats.
- The Wav2Vec2-base + Nes2Net run
  `outputs/ODSS_Wav2Vec2_Nes2Net_20261119_114732` has validation metrics saved
  through epoch 3: ACC 0.679, F1 0.629, EER 0.369, and minDCF 0.981. Its log
  continues into epoch 4, step 2,000, but the available artifacts do not
  establish that training completed or that this run was evaluated on the
  held-out test split. Treat these as intermediate validation results.
- The MFCC smoke run
  `outputs/ODSS_MFCC_Nes2Net_3EpochSmoke_20261120_104831` completed three
  epochs on the reduced split. Epoch 3 validation metrics were ACC 0.425,
  F1 0.416, EER 0.55, and minDCF 1.0. This is a pipeline smoke test, not a
  benchmark.
- The `audiomentations` baseline comparison and actual CLAP training remain
  unrun. The integration/test results for those components are recorded in
  their dated history entries below.

## Prerequisites and preflight

Run commands from the repository root:

```powershell
Set-Location C:\Users\91991\mlproject\deepfense-framework
```

Before training:

1. Use the repository virtual environment at `.\.venv\Scripts\python.exe`.
2. Ensure the three ODSS Parquet files and the audio tree listed above exist.
   If they move, update both experiment configs.
3. Ensure the config's model dependencies are installed. The Wav2Vec2
   checkpoint is `facebook/wav2vec2-base`; the first run may need Hugging Face
   network access to download it.
4. For the augmentation experiment, install its optional dependency:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -e ".[audio-augmentations]"
   ```

5. The configs request CUDA. Verify that CUDA is available before a long run.
   These experiments should run sequentially on the 4 GB GTX 1650; avoid
   launching both training jobs at the same time.

The baseline config is
[`odss_local.yaml`](../deepfense/config/experiments/odss_local.yaml). It has no
augmentation. The comparison config is
[`odss_local_audiomentations.yaml`](../deepfense/config/experiments/odss_local_audiomentations.yaml).
Its Gaussian-noise augmentation is configured only under `data.train`;
validation and test remain clean.

For general dataset acquisition and Parquet path troubleshooting, see the
[dataset setup guide](dataset_setup_and_running.md) and
[Hugging Face Hub guide](07_huggingface_hub.md).

## Command runbook

### Focused augmentation tests

These tests do not train a model. They check identity behavior when probability
is zero, output shape/dtype/finite values, unsupported transform errors,
pickling, and a small `StandardDataset` DataLoader run with two Windows
spawn-mode workers.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_audiomentations_transform.py" -v
```

Checkpoint save/resume behavior can be tested independently with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_checkpointing.py" -v
```

### Train the baseline and augmented runs

Train these as separate, sequential runs. Each run creates a timestamped
directory under `.\outputs`; note each directory from the training log.

```powershell
.\.venv\Scripts\python.exe train.py --config .\deepfense\config\experiments\odss_local.yaml
```

After the baseline finishes, run the augmentation experiment:

```powershell
.\.venv\Scripts\python.exe train.py --config .\deepfense\config\experiments\odss_local_audiomentations.yaml
```

Training requires the train and validation audio/Parquet inputs. The configs
monitor validation EER (lower is better) and request ACC, F1, EER, and minDCF.
Use the best checkpoint from each run for evaluation when available.

The ODSS configs set `training.checkpoint_every_steps: 500`. This writes a
rolling checkpoint at `.\outputs\<run-folder>\ckpts\latest.pth` every 500
optimizer updates and at epoch boundaries. The same file is overwritten each
time. Validation improvements also write retained snapshots named
`ckpt_epochNNN_stepNNNNNN.pth` under `ckpts` and update
`.\outputs\<run-folder>\best_model.pth`.

### Resume a run

To resume from the latest periodic checkpoint, use the actual run directory:

```powershell
.\.venv\Scripts\python.exe train.py `
  --config .\deepfense\config\experiments\odss_local.yaml `
  --resume .\outputs\ODSS_Wav2Vec2_Nes2Net_YYYYMMDD_HHMMSS\ckpts\latest.pth
```

Periodic checkpoints resume at the next batch within the saved epoch. The
epoch's shuffled sample order is deterministic from the configured seed; random
cropping and augmentation randomness are not restored bit-for-bit. Epoch-end
checkpoints resume at the next epoch; best checkpoints resume at their recorded
position. Resuming creates a new timestamped output directory; the source
checkpoint stays in its original run directory and is copied into the new run's
`ckpts\latest.pth` before training resumes. Resume only from a checkpoint
created for the same model/configuration.

### Test each checkpoint

The config must match the checkpoint's model architecture, and its `data.test`
section must point at the intended test split. Run both evaluations against the
same ODSS test set:

```powershell
.\.venv\Scripts\python.exe test.py `
  --config .\deepfense\config\experiments\odss_local.yaml `
  --checkpoint .\outputs\ODSS_Wav2Vec2_Nes2Net_YYYYMMDD_HHMMSS\best_model.pth
```

```powershell
.\.venv\Scripts\python.exe test.py `
  --config .\deepfense\config\experiments\odss_local_audiomentations.yaml `
  --checkpoint .\outputs\ODSS_Wav2Vec2_Nes2Net_Audiomentations_YYYYMMDD_HHMMSS\best_model.pth
```

Replace the example timestamped run directories and checkpoint names with the
ones actually produced. The test script writes results alongside the
checkpoint.

### Infer on audio files

Inference does not read the Parquet splits. Supply an audio file, the matching
config, and its trained checkpoint:

```powershell
.\.venv\Scripts\python.exe .\simple.infer.py .\path\to\sample.wav `
  --config .\deepfense\config\experiments\odss_local.yaml `
  --checkpoint .\outputs\ODSS_Wav2Vec2_Nes2Net_YYYYMMDD_HHMMSS\best_model.pth
```

Use the augmentation experiment's config if inferring with that experiment's
checkpoint. For input options, manifests, and JSON output, see the
[dataset setup guide](dataset_setup_and_running.md#7-infer-on-audio-files).

### Train, test, and infer with CLAP

The CLAP frontend uses the same ODSS Parquet/audio inputs as the other configs.
Its first model initialization downloads the LAION checkpoint and feature
extractor from Hugging Face; no additional pip package is needed.

```powershell
.\.venv\Scripts\python.exe train.py --config .\deepfense\config\experiments\odss_local_clap.yaml
```

```powershell
.\.venv\Scripts\python.exe test.py `
  --config .\deepfense\config\experiments\odss_local_clap.yaml `
  --checkpoint .\outputs\ODSS_CLAP_MLP_YYYYMMDD_HHMMSS\best_model.pth
```

```powershell
.\.venv\Scripts\python.exe .\simple.infer.py .\path\to\sample.wav `
  --config .\deepfense\config\experiments\odss_local_clap.yaml `
  --checkpoint .\outputs\ODSS_CLAP_MLP_YYYYMMDD_HHMMSS\best_model.pth
```

Replace the example timestamp with the actual run directory. The checkpoint
has not yet been downloaded or trained in this workspace.

## Project history

### Earlier project work

- Reviewed DeepFense's registry-driven pipeline: Parquet metadata and audio
  loading, transforms, frontend/backend, loss, trainer, metrics, and inference.
- Added a dataset setup guide explaining metadata versus audio, local paths,
  configuration, and train/test/inference commands.
- Prepared ODSS metadata and source-ID-grouped splits for this experiment.
- Fixed relative/absolute `root_dir` path handling.
- Fixed Windows DataLoader spawn pickling by replacing a lambda collator and
  local transform closures with picklable callables.
- Investigated WaveFake and CompSpoof as additional data options. The WaveFake
  archive download was previously reported stalled before completion, and the
  CompSpoof audio attempt returned an authorization error. Their current local
  download status has not been verified; neither is part of the ODSS runs.
- A prior ODSS training/resume attempt was reported, but the latest known
  process/checkpoint state was uncertain. Do not assume that run completed;
  identify a valid checkpoint before resuming.

### 2026-11-20 — Integrate and verify audiomentations

**Plan**

- Add an optional external waveform augmentation without making it mandatory
  for existing DeepFense users.
- Preserve the unaugmented ODSS config as a control.
- Test the transform, serialization, and data-loader integration before
  starting a GPU comparison.

**Implemented**

- Added a registered `audiomentations` transform adapter with an explicit
  allowlist (`AddGaussianNoise` and `Gain`), mono-input and length-preservation
  checks, and a helpful optional-dependency error.
- Added the `audio-augmentations` optional dependency extra.
- Added an ODSS augmentation config with noise augmentation on training only.
- Added focused unit tests and updated augmentation documentation.

**Verification**

- Installed `audiomentations` 0.43.1 in the project virtual environment.
- All five focused unit/integration tests passed, including a two-worker
  spawn-mode loader test.
- Loaded a batch of two real ODSS examples with the augmentation config; the
  resulting tensor had shape `(2, 64600)` and contained both labels.
- Confirmed the augmentation config matches the baseline except for its
  experiment name and training augmentation.
- No baseline or augmented training/evaluation run has been completed yet.

**Next**

1. Confirm the machine is ready for training and record the baseline run
   directory, duration, and best validation metrics.
2. Train the augmentation config with the same seed and splits; record the
   same details.
3. Test both best checkpoints on the same held-out test split and record ACC,
   F1, EER, minDCF, and runtime.
4. Decide whether to retain or extend the augmentation based on those results.

### 2026-11-20 — Add a LAION CLAP frontend experiment

**Plan**

- Explore CLAP as an alternate pretrained audio representation on the prepared
  ODSS splits.
- Reuse the project's existing Transformers dependency and avoid adding the
  separate `laion-clap` package.
- Keep the model frozen and use a small trainable MLP head.

**Implemented**

- Added a registered CLAP frontend backed by the LAION checkpoint
  `laion/clap-htsat-unfused`.
- The frontend resamples the current 16 kHz waveform input to CLAP's 48 kHz
  rate, applies the upstream feature extractor, and returns one 512-dimensional
  vector per clip in the framework's `[Batch, Time, Channels]` shape.
- Added a separate ODSS config using an MLP head with the same data splits and
  training settings.
- Added tests for sample-rate conversion, frozen behavior, invalid inputs, and
  the frontend-to-detector-to-loss path.

**Verification**

- Checked the local Transformers 4.57.6 CLAP APIs and the Hugging Face CLAP
  feature-extractor output shape and 48 kHz sampling rate.
- All four focused CLAP tests pass; the experiment YAML parses and the `clap`
  frontend is registered.
- Tests use a stub model and do not download or validate the actual pretrained
  checkpoint. No CLAP training has been run.

**Next**

1. Run the focused tests documented in
   [Frontends](components/frontends.md).
2. With network access available, start the CLAP config once to download and
   validate the actual checkpoint, then measure runtime and memory before
   committing to a full run.
3. Keep CLAP results separate from the Wav2Vec2 + augmentation comparison;
   they change the frontend and backend architecture.

### 2026-11-20 — Add periodic, resumable checkpoints

**Plan**

- Add a configurable save interval that checkpoints only at optimizer-update
  boundaries, avoiding partial gradient-accumulation state.
- Keep one rolling recovery checkpoint to limit disk usage.
- Resume from the next batch in the saved epoch with the same shuffled sample
  order.

**Implemented**

- Added `training.checkpoint_every_steps`; it is disabled when omitted and set
  to 500 in the three ODSS experiment configs.
- Periodic and epoch-end saves overwrite
  `.\outputs\<run-folder>\ckpts\latest.pth` using an atomic replacement.
- Retained best-metric snapshots under `ckpts\ckpt_epochNNN_stepNNNNNN.pth`
  and `best_model.pth` at the run root.
- Checkpoints store epoch, batch index, global step, optimizer, scheduler, and
  model state. Training uses a deterministic per-epoch sampler when resumable
  checkpointing is enabled.
- Updated the resume logic and runbooks. Mid-epoch resume continues at the next
  batch, but random cropping and augmentation randomness are not replayed
  bit-for-bit.

**Verification**

- Checkpointing tests cover rolling replacement, the existing best-checkpoint
  paths, deterministic sampler offsets, and an interrupted/resumed toy training
  loop.
- All four checkpointing tests pass; the full focused suite passes all 13 tests.
- No ODSS training job was started.

### 2026-11-20 — Plan a three-epoch ODSS baseline run

**Plan**

- Run three full training epochs with the baseline Wav2Vec2-base + Nes2Net
  model, leaving the ten-epoch control config unchanged.
- Keep the prepared seed, splits, batch size, and periodic checkpoint cadence.

**Preflight**

- Confirmed no existing DeepFense training process was running.
- Confirmed train/validation/test Parquet files and sampled audio paths exist.
- Confirmed CUDA is available on the GTX 1650 (4 GB) and the
  `facebook/wav2vec2-base` config and weights are already cached.
- Confirmed the dedicated three-epoch config differs from the baseline only
  in its experiment name and epoch count.

**Config and command**

- Config: [`odss_local_3epoch.yaml`](../deepfense/config/experiments/odss_local_3epoch.yaml)
- Command: `.\.venv\Scripts\python.exe train.py --config .\deepfense\config\experiments\odss_local_3epoch.yaml`

**Outcome**

- Started at 2026-11-20 07:37 local time in
  `outputs/ODSS_Wav2Vec2_Nes2Net_3EpochTest_20261120_073722`.
- At the latest check, epoch 1 had reached 235/2,629 batches; the logged
  running average loss was 0.7004 at batch 200.
- Current throughput is about four seconds per batch, projecting roughly
  2 hours 55 minutes per epoch (about 9 hours total); this is an estimate,
- The full-dataset run was stopped on request at batch 300 of epoch 1 before
  any epoch completed or a checkpoint was written. It produced no evaluation
  metrics.

### 2026-11-20 — Prepare a reduced three-epoch smoke run

- Added [`odss_local_3epoch_smoke.yaml`](../deepfense/config/experiments/odss_local_3epoch_smoke.yaml),
  which retains the same model and ODSS splits but caps each class at 100
  examples per split (200 train, 200 validation, 200 test).
- Reduced the checkpoint cadence to every 10 optimizer updates for this small
  run. The ordinary baseline configs remain unchanged.
- Instantiated all three datasets from the config and verified the expected
  100/100 class counts.
- Command:
  `.\.venv\Scripts\python.exe train.py --config .\deepfense\config\experiments\odss_local_3epoch_smoke.yaml`
- The smaller run is prepared but has not been started.

### 2026-11-20 — MFCC frontend

- Added a `torchaudio` MFCC frontend that produces frame-wise features and
  requires no pretrained download.
- Added [`odss_local_mfcc_smoke.yaml`](../deepfense/config/experiments/odss_local_mfcc_smoke.yaml):
  64 MFCC coefficients, Nes2Net, and three epochs on up to 100 clips per
  class per split. This is a pipeline smoke test, not a full benchmark.
- Training was run for three epochs using:
  `.\.venv\Scripts\python.exe train.py --config .\deepfense\config\experiments\odss_local_mfcc_smoke.yaml`
- The completed output is
  `outputs/ODSS_MFCC_Nes2Net_3EpochSmoke_20261120_104831`. Validation metrics
  moved from ACC 0.475 / EER 0.52 at epoch 1 to ACC 0.425 / EER 0.55 at epoch
  3. This small smoke run verifies the pipeline; it is not evidence that MFCC
  is a competitive detector.
- Set the frontend's `sample_rate` to the actual loaded audio rate and keep
  `n_mfcc`, backend `input_dim`, and the mean-pooled loss `embedding_dim`
  consistent.
- Three focused frontend tests passed. A real batch of eight ODSS clips also
  passed a CUDA forward/backward check with finite loss and `[8, 64]`
  embeddings.

### 2026-11-23 — Make journal and local data tracking explicit

**Done**

- Consolidated the existing project journal/runbook as `docs/journal.md` and
  updated documentation navigation and references.
- Added `/data/` to the repository `.gitignore` so the root-level local data
  directory is not picked up by Git; this does not ignore `deepfense/data/`.
- Reconciled the MFCC smoke-run status and recorded its output metrics, along
  with the available intermediate Wav2Vec2 validation results.
- Going forward, update this journal in the same change as each meaningful
  implementation, configuration, documentation, test, or experiment-status
  change. Record what changed, how it was verified, and what remains.

### 2026-11-23 — Test resumed Wav2Vec2 baseline

- The resumed run `outputs/ODSS_Wav2Vec2_Nes2Net_20261123_142541` completed
  epoch 4 (training loss 0.5994) and saved its best checkpoint at step 10,516.
  Epoch 4 validation metrics: ACC 0.6789, macro F1 0.6402, EER 0.3486,
  minDCF 0.9930. Its log shows epoch 5 began; no training process was running
  when testing started.
- Evaluated the epoch 4 `best_model.pth` using the unaugmented baseline config:

  ```powershell
  .\.venv\Scripts\python.exe test.py `
    --config .\deepfense\config\experiments\odss_local.yaml `
    --checkpoint .\outputs\ODSS_Wav2Vec2_Nes2Net_20261123_142541\best_model.pth
  ```

- Test: 4,486 ODSS examples (1,655 bonafide, 2,831 spoof), loss 0.5899,
  ACC 0.6812, macro F1 0.6465, EER 0.3558, minDCF 0.9742. Results were
  written to `outputs/ODSS_Wav2Vec2_Nes2Net_20261123_142541/results.json`,
  and 4,486 prediction rows were verified in
  `results/predictions/ODSS_predictions.txt` under that run.
- Interpretation: the current CrossEntropy score is the bonafide class logit;
  ACC and F1 threshold that logit at zero, not the two-logit argmax. The
  prediction file's `score_class0` is `1 - score_class1`, not a class
  probability or the actual class-0 logit. EER and minDCF use the score ranking.
  Windows console/file logging emitted encoding errors for emoji, but the
  process exited successfully and the metrics and prediction files were saved.
- This is an interim held-out test result. Avoid using the test split for
  hyperparameter selection; select further changes on validation data.

### 2026-11-23 — Continue baseline with batch size 10 and triple learning rate

- Prepared a separate one-epoch continuation from the epoch-4 boundary checkpoint
  `outputs/ODSS_Wav2Vec2_Nes2Net_20261123_142541/ckpts/latest.pth`. It retains
  the model, Adam state, data and metrics; the train batch size is 10 instead
  of 8, and the learning rate is 0.00003 instead of 0.00001.
- [`odss_local_epoch5_bs10_lr3e5.yaml`](../deepfense/config/experiments/odss_local_epoch5_bs10_lr3e5.yaml)
  sets `epochs: 5` to end after the fifth epoch. Validation and test batch sizes
  remain 8. This differs in two hyperparameters and is not an isolated
  comparison of either change.
- Standalone `train.py` accepts an explicit `--resume-learning-rate` override
  after loading optimizer state, before writing the resumed rolling checkpoint.
  The override requires `--resume`, rejects invalid rates and is not supported
  with a scheduler; without it, the checkpoint's rate is preserved.
- Six checkpointing tests passed. A real 10-clip ODSS batch using the epoch-4
  checkpoint completed a CUDA forward/backward and Adam update at the requested
  rate; peak PyTorch allocated GPU memory was 1,644 MiB in that check.
- Start command:

  ```powershell
  .\.venv\Scripts\python.exe train.py `
    --config .\deepfense\config\experiments\odss_local_epoch5_bs10_lr3e5.yaml `
    --resume .\outputs\ODSS_Wav2Vec2_Nes2Net_20261123_142541\ckpts\latest.pth `
    --resume-learning-rate 0.00003
  ```

- The new run is a continuation, not a fresh five-epoch experiment; use
  validation results for subsequent decisions rather than repeatedly tuning
  on the held-out test set. When resuming a mid-epoch checkpoint, do not change
  batch size.
- Started at 18:10 in
  `outputs/ODSS_Wav2Vec2_Nes2Net_Epoch5_BS10_LR3e5_20261123_181010`.
  The log confirms the 0.00003 override and loading of the epoch-4 checkpoint;
  epoch 5 was progressing at the initial check. No epoch-5 metrics are
  available yet. The initial rolling checkpoint in the new run is the
  epoch-4 state with the updated learning rate.
- Stopped this background run on request at approximately batch 400 of epoch 5,
  before its first periodic checkpoint. Its `ckpts/latest.pth` remains the
  epoch-4 boundary (step 10,516); the epoch-5 batches must be repeated.
  A separate run from the user's terminal was already active when checked;
  it was not stopped.

### 2026-11-24 — Test epoch-5 continuation

- The continuation run
  `outputs/ODSS_Wav2Vec2_Nes2Net_Epoch5_BS10_LR3e5_20261123_191616`
  completed epoch 5 at step 12,619, with training loss 0.5592. Its validation
  metrics were ACC 0.6685, macro F1 0.6598, EER 0.3268 and minDCF 0.9825.
  The best checkpoint is `best_model.pth` in that run directory.
- Tested that checkpoint using its saved `config.yaml` and the complete ODSS
  test split. The command below enables UTF-8 for Windows console logging:

  ```powershell
  $env:PYTHONUTF8 = '1'
  .\.venv\Scripts\python.exe test.py `
    --config .\outputs\ODSS_Wav2Vec2_Nes2Net_Epoch5_BS10_LR3e5_20261123_191616\config.yaml `
    --checkpoint .\outputs\ODSS_Wav2Vec2_Nes2Net_Epoch5_BS10_LR3e5_20261123_191616\best_model.pth
  ```

- Test: 4,486 clips (1,655 bonafide, 2,831 spoof), loss 0.5986,
  ACC 0.6636, macro F1 0.6560, EER 0.3252, minDCF 0.9756.
  The process exited successfully, all metrics were finite and all 4,486
  prediction rows were present. Outputs are in that run's `results.json`,
  `test.log`, and `results/predictions/ODSS_predictions.txt`.
- Against the earlier epoch-4 test, EER fell from 0.3558 to 0.3252, while
  accuracy fell from 0.6812 to 0.6636. Training continued for another epoch
  and both batch size and learning rate changed, so the results do not isolate
  either setting's effect. See the preceding entry for score and prediction
  file caveats. Because the test set has now been examined more than once,
  use validation for further tuning and a fresh held-out set for an unbiased
  final assessment.

### 2026-11-24 — Test epoch-6 continuation

- The run `outputs/ODSS_Epoch6_BS10_LR3e5_20261124_003628` completed epoch 6
  at step 14,722, with training loss 0.5257. Its validation metrics were
  ACC 0.6149, macro F1 0.6148, EER 0.3124, and minDCF 0.9964.
- Evaluated its epoch-6 `best_model.pth` using its saved config:

  ```powershell
  $env:PYTHONUTF8 = '1'
  .\.venv\Scripts\python.exe test.py `
    --config .\outputs\ODSS_Epoch6_BS10_LR3e5_20261124_003628\config.yaml `
    --checkpoint .\outputs\ODSS_Epoch6_BS10_LR3e5_20261124_003628\best_model.pth
  ```

- Test: 4,486 clips (1,655 bonafide, 2,831 spoof), loss 0.7116, ACC 0.6248,
  macro F1 0.6247, EER 0.3214, and minDCF 0.9693. All metrics were finite
  and all 4,486 prediction rows were present. Outputs are in that run's
  `results.json`, `test.log`, and `results/predictions/ODSS_predictions.txt`.
- Versus epoch 5, test EER fell from 0.3252 to 0.3214 and accuracy fell from
  0.6636 to 0.6248. See the epoch-4 entry for score and prediction-file
  caveats. Use validation data for further tuning; repeated inspection of the
  test set compromises its independence for model selection.

### 2026-11-24 — Correct binary CrossEntropy scores

Binary CrossEntropy now scores each example as the bonafide logit minus the
spoof logit. For the ODSS mapping (bonafide 1, spoof 0), thresholding this score
at zero agrees with the two-class decision, and its sigmoid is the bonafide
softmax probability. The loss supports a reversed bonafide index for score
direction, but the ACC/F1 scalar-score metrics assume class 1 is bonafide;
reversed label mappings are not supported by this evaluation path.

The two evaluation entrypoints now export the actual class logits in
`score_class0` and `score_class1` for binary CrossEntropy; these columns are
not probabilities. `test.py --split val --output-dir <new-directory>` evaluates
validation without overwriting test outputs. Checkpoints created after the fix
include a score-version marker. Resuming a legacy binary CrossEntropy checkpoint
with a score-based monitor resets its saved best metric, because the legacy and
corrected scores are not comparable; a loss monitor retains its saved value.
The model and optimizer states are unchanged.

The old held-out test numbers above remain historical records, not corrected
results. The saved best checkpoints were originally chosen using the old score,
so comparing them cannot recover checkpoints that were never saved. The test
set has already been inspected multiple times and is not being reused for
checkpoint selection.

Corrected validation results, each on 4,513 ODSS examples:

| Saved checkpoint | Loss | ACC | Macro F1 | EER | minDCF |
| --- | ---: | ---: | ---: | ---: | ---: |
| Epoch 4 | 0.6016 | 0.6842 | 0.6337 | 0.3517 | 0.9920 |
| Epoch 5 | 0.6047 | 0.6756 | 0.6621 | 0.3299 | 0.9822 |
| Epoch 6 | 0.7085 | 0.6215 | 0.6212 | 0.3166 | 0.9957 |

Epoch 6 has the lowest validation EER of these saved checkpoints, though its
loss and zero-threshold accuracy are worse than epoch 5's. The reported loss
is the evaluation loop's mean of batch losses, not a sample-weighted mean.
Prediction row counts, finite values, and metrics recomputed from exported
logits were checked for all three runs. This selection uses validation only;
the previous test-set inspections limit its value as a fully untouched final
assessment.

Each saved config and checkpoint was evaluated using the following pattern,
with the output in a separate `validation_corrected` subdirectory:

```powershell
$runs = @(
  ".\outputs\ODSS_Wav2Vec2_Nes2Net_20261123_142541",
  ".\outputs\ODSS_Wav2Vec2_Nes2Net_Epoch5_BS10_LR3e5_20261123_191616",
  ".\outputs\ODSS_Epoch6_BS10_LR3e5_20261124_003628"
)
foreach ($run in $runs) {
  .\.venv\Scripts\python.exe test.py --config "$run\config.yaml" `
    --checkpoint "$run\best_model.pth" --split val `
    --output-dir "$run\validation_corrected"
  if ($LASTEXITCODE -ne 0) { break }
}
```

### 2026-11-24 — Inspect corrected validation decisions

Analyzed the saved epoch-5 and epoch-6 validation logits without running the
test split. The validation set has 2,858 spoof and 1,655 bonafide examples.
False acceptance means a spoof is classified as bonafide; false rejection means
a bonafide example is classified as spoof.

| Checkpoint and threshold | False acceptance | False rejection | Accuracy |
| --- | ---: | ---: | ---: |
| Epoch 5, score > 0 | 883/2,858 (30.90%) | 581/1,655 (35.11%) | 67.56% |
| Epoch 6, score > 0 | 1,390/2,858 (48.64%) | 318/1,655 (19.21%) | 62.15% |
| Epoch 6, score > 0.525987 | 905/2,858 (31.67%) | 524/1,655 (31.66%) | 68.34% |

The last row uses the approximate equal-error threshold selected on this same
validation set; it is an in-sample diagnostic, not an independently validated
deployment threshold. Epoch 5's equal-error threshold is approximately
-0.048961. At the zero threshold the median score shifted from -0.37593 to
-0.03840 for spoof, and from 0.31487 to 1.11581 for bonafide. Among incorrect
predictions, the proportion with maximum softmax probability above 0.9 rose
from 4.17% to 9.72%. These observations are consistent with a shift in the
decision boundary and more confident errors, but do not alone establish the
cause of the increased loss.

An operating threshold must be chosen against the intended costs of accepting
spoof versus rejecting bonafide audio and later checked on independent data.

### 2026-11-24 — Prepare a spoof-focused continuation comparison

The user prioritizes rejecting spoof audio. As a provisional, not validated
operating target, choose at most 5% spoof false acceptance on the validation
set. For epoch 6, classifying as bonafide when the logit difference is
strictly greater than **1.96277845** accepts 142/2,858 spoof examples (4.97%)
but rejects 1,226/1,655 bonafide examples (74.08%). For comparison, a
10% target uses 1.47208262 and rejects 1,007/1,655 bonafide examples
(60.85%). This severe trade-off makes the model unsuitable for unattended
deployment based on these results alone. These thresholds were chosen and
assessed on the same validation data and may not transfer. They have not been
added to inference; validate the selected operating point on fresh,
source-disjoint data. Inference's softmax probabilities are not assumed to be
calibrated.

Prepared, but did not train, two one-epoch continuations from the same
epoch-6 best checkpoint:

- [`odss_epoch7_control.yaml`](../deepfense/config/experiments/odss_epoch7_control.yaml):
  no audio augmentation.
- [`odss_epoch7_noise.yaml`](../deepfense/config/experiments/odss_epoch7_noise.yaml):
  the tagged augmentation config's Gaussian noise, applied with probability
  0.5 during training only.

Both use batch size 10, Adam learning rate 0.00003, seed 42, identical data,
validation settings and architecture, and stop after epoch 7. The only
differences between the two configs are experiment name and training
augmentation. A real-batch preflight built both loaders, found 21,026 examples
and 2,103 batches apiece, verified the first epoch-7 batch has identical IDs,
and checked that the noise branch produces finite, changed audio. Different
random-number consumption means augmentation/cropping are not guaranteed to
be paired sample-for-sample.

Run sequentially from the repository root in PowerShell:

```powershell
$env:PYTHONUTF8 = '1'
$checkpoint = '.\outputs\ODSS_Epoch6_BS10_LR3e5_20261124_003628\best_model.pth'
.\.venv\Scripts\python.exe train.py `
  --config .\deepfense\config\experiments\odss_epoch7_control.yaml `
  --resume $checkpoint
if ($LASTEXITCODE -eq 0) {
  .\.venv\Scripts\python.exe train.py `
    --config .\deepfense\config\experiments\odss_epoch7_noise.yaml `
    --resume $checkpoint
}
```

Both runs restore the same checkpoint's model and optimizer state and learning
rate; the source checkpoint is unchanged. The legacy EER best metric resets on
resume, so an epoch-7 best checkpoint is not automatically better than epoch 6.
After both runs finish, compare corrected validation EER, loss and false
rejection at the same validation false-acceptance target; compare with epoch 6
as well. The one-seed continuation measures the effect of introducing noise
for one epoch, not the effect of training with augmentation from scratch.
Do not use the test split for this comparison.

### 2026-11-24 — Epoch-7 comparison progress

The control run `outputs/ODSS_Epoch7_Control_BS10_LR3e5_20261124_114439`
completed epoch 7 and saved its best checkpoint. Its training loss was 0.5010;
end-of-epoch validation reported loss 0.6534, ACC 0.6678, macro F1 0.6671,
EER 0.2834 and minDCF 0.9929.

The noise continuation `outputs/ODSS_Epoch7_Noise_BS10_LR3e5_20261124_144424`
started from the same epoch-6 checkpoint at 14:44 and completed at 17:54.
Its training loss was 0.5975; end-of-epoch validation reported loss 0.7919,
ACC 0.6096, macro F1 0.6095, EER 0.3293 and minDCF 0.9838. It saved the
epoch-7 best and rolling checkpoints. The control had better EER, ACC and
F1, while the noise run had lower minDCF; these are results from one
continuation and one seed, not a general conclusion about augmentation.

Both best checkpoints were also evaluated on validation with `test.py --split
val`, writing to separate `validation_comparison` directories inside their
respective run folders. Each produced 4,513 prediction rows; class counts and
finite scores were verified and ACC, F1 and EER were independently recomputed
from the exported class logits. The new results match the training-time
validation metrics.

At the provisional validation target of at most 5% spoof false acceptance,
the thresholds below were selected separately for each model, using the
exported logit difference and classifying scores strictly above the threshold
as bonafide:

| Model | Threshold (approx.) | Spoof accepted | Bonafide rejected |
| --- | ---: | ---: | ---: |
| Epoch 6 | 1.96277845 | 142/2,858 (4.97%) | 1,226/1,655 (74.08%) |
| Epoch 7 control | 2.23615229 | 142/2,858 (4.97%) | 1,088/1,655 (65.74%) |
| Epoch 7 noise | 2.78995276 | 142/2,858 (4.97%) | 1,233/1,655 (74.50%) |

The control is preferable on validation EER and false rejection at this
operating target, but still rejects nearly two-thirds of genuine clips. The
thresholds and rates are in-sample, and independent validation is needed.
The held-out test set was not used for this comparison.

### 2026-11-24 — Prepare epoch-8 control continuation

Prepared [`odss_epoch8_control.yaml`](../deepfense/config/experiments/odss_epoch8_control.yaml)
to continue the epoch-7 control for one epoch. It differs from the epoch-7
control config only in experiment name and total epoch count. The epoch-7 best
checkpoint is an epoch-boundary checkpoint with corrected-score EER 0.283399
and optimizer learning rate 0.00003. The preflight verified 21,026 training
examples and 2,103 batches.

Run from the repository root in PowerShell:

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe train.py `
  --config .\deepfense\config\experiments\odss_epoch8_control.yaml `
  --resume .\outputs\ODSS_Epoch7_Control_BS10_LR3e5_20261124_114439\best_model.pth
```

This creates a new run directory and leaves the epoch-7 checkpoint unchanged.
The corrected EER best metric is retained on resume. If epoch 8 does not
improve EER, the new run will not have `best_model.pth`; its epoch-8 weights
will still be in `ckpts/latest.pth` after completion. Compare epoch 8 with
epoch 7 on validation, including false rejection at the same provisional
5% spoof-acceptance target.

The run `outputs/ODSS_Epoch8_Control_BS10_LR3e5_20261124_191308` completed
epoch 8 at step 18,928. Training loss was 0.4832. Validation loss was 0.5559,
ACC 0.7348, macro F1 0.7212, EER 0.2701 and minDCF 0.9415; all improved over
the epoch-7 control. A new best checkpoint and epoch-boundary rolling
checkpoint were saved.

The saved checkpoint was separately evaluated on validation in
`validation_comparison`. All 4,513 prediction rows and finite scores were
verified; ACC, F1 and EER recomputed from exported logits matched the
evaluation results. At the provisional validation target of at most 5%
spoof false acceptance, a logit-difference threshold of approximately
1.76555425 (bonafide if strictly greater) accepted 142/2,858 spoof clips
(4.97%) and rejected 1,070/1,655 bonafide clips (64.65%). Epoch 7 rejected
1,088/1,655 bonafide clips (65.74%) at the same target. These thresholds
were selected and measured on the same validation split and require
independent validation. The test split was not used.

### 2026-11-25 — Diagnose epoch-8 validation errors

Investigated the saved validation predictions without running training or
using the test split. Prediction IDs and labels matched Parquet row order;
IDs are not unique because spoof clips can share their original source ID.
There are 1,655 bonafide examples and 2,858 spoof examples from 1,655 source
IDs. Rates are clip-level and correlated examples are not independent.

At the provisional 5% spoof-acceptance threshold (approximately 1.76555),
the model accepted 585/1,655 bonafide clips (35.35%). Acceptance of spoof
clips differed by generator: 67/1,655 VITS clips (4.05%) and 75/1,203
FastPitch-HiFiGAN clips (6.23%). The generators are not equally represented
across corpora, so these numbers do not isolate generator effects. Genuine
acceptance also varied by source corpus: 176/566 HiFi-TTS (31.10%),
70/273 HUI-ACG (25.64%), 110/364 OpenSLR-ES (30.22%), and 229/452 VCTK
(50.66%). These are descriptive associations, not a diagnosis of cause.

Validation currently repeats clips shorter than 4.0375 seconds and uses only
the first 4.0375 seconds of longer ones. From audio headers, 319/1,655
bonafide clips (19.27%) are longer than that. At the same threshold,
acceptance was 77/319 (24.14%) for longer bonafide clips and 508/1,336
(38.02%) for shorter ones. Duration and corpus are confounded: for example,
all validation HiFi-TTS and VCTK bonafide clips are shorter than the cutoff,
so this does not establish that cropping caused the discrepancy.

Other in-sample validation operating points illustrate the trade-off:
at ~10% spoof acceptance the model rejects 830/1,655 genuine clips (50.15%),
and at ~20% it rejects 565/1,655 (34.14%). Changing the threshold alone does
not improve the model's ranking. These diagnostic thresholds were selected
and evaluated on the same validation split; none are deployment guarantees.

### 2026-11-25 — Evaluate multiple crops

Added an opt-in `test.py --split val --multi-crop` experiment; standard
evaluation, training and inference are unchanged. For each clip longer than
4.0375 seconds, it evaluates the first, middle and last windows and averages
their class logits before deriving the binary score. Shorter clips retain the
existing repeat-padding and single-window behavior. The option rejects
incompatible preprocessing, non-binary CrossEntropy models, the test split and
existing output directories.

On the epoch-8 validation split, with 4,513 prediction rows checked:

| Evaluation | EER | ACC | F1 | Genuine rejected at ~5% spoof acceptance |
| --- | ---: | ---: | ---: | ---: |
| First crop | 0.2701 | 0.7348 | 0.7212 | 1,070/1,655 (64.65%) |
| Three crops | 0.2484 | 0.7611 | 0.7464 | 995/1,655 (60.12%) |

Both operating points accepted 142/2,858 spoof clips (4.97%) and were selected
separately on the same validation set. The approximate multi-crop threshold is
1.54318017. For the 3,507 short clips, scores exactly matched the first-crop
evaluation; at their respective thresholds, rejected short bonafide clips
decreased from 828 to 767 and rejected long bonafide clips from 242 to 228.
Thus, threshold movement contributes to the overall change. These in-sample
results need confirmation on fresh source-disjoint data, and the threshold
has not been integrated into inference.

Reproduce using a **new** output directory:

```powershell
.\.venv\Scripts\python.exe test.py `
  --config .\outputs\ODSS_Epoch8_Control_BS10_LR3e5_20261124_191308\config.yaml `
  --checkpoint .\outputs\ODSS_Epoch8_Control_BS10_LR3e5_20261124_191308\best_model.pth `
  --split val --multi-crop --output-dir .\outputs\ODSS_Epoch8_Control_BS10_LR3e5_20261124_191308\validation_multicrop
```

Validation included seven focused scoring/multi-crop tests, syntax checks, and
a comparison of the first crop against standard preprocessing on 100 real
clips. Evaluation metrics were independently recomputed from exported logits.
The test split was not used.

### 2026-11-25 — Add optional multi-crop inference

Added `simple.infer.py --multi-crop` and shared the validation crop logic
between inference and `test.py`. The mode uses validation preprocessing and
sample rate, averages first/middle/last class logits for long clips, and
reports `crop_count` in JSON. Ordinary inference remains the default.

The binary decision threshold remains 0.5 on softmax bonafide probability
with `>=`; no threshold from the experiment is automatically applied.
That default does not establish a 5% spoof-acceptance rate, and the experiment
and operating point still need fresh source-disjoint validation.

Ten focused scoring and inference tests passed, and Pylance syntax checks
found no errors. Using the epoch-8 checkpoint on one short and one long
validation clip, multi-crop inference returned one and three crops and matched
saved multi-crop scores within 0.000023. Default inference matched saved
first-crop scores within 0.000004 and retained its output shape and threshold.
The test split was not used.

### 2026-11-25 — Prepare independent evaluation and epoch-9 control

The local WaveFake `generated_audio.zip` is incomplete: its ZIP end record is
absent, and Python cannot open it as a ZIP. `D:\DeepFenseData\LJSpeech` has no
audio. The local CompSpoof files are metadata only; their labels include mixed
classes and require a separately defined evaluation protocol. No fresh
independent evaluation audio has been established.

The official WaveFake v1.1 record lists a 23.4 GB generated-audio archive and
does not redistribute reference recordings; LJ Speech is a separate 2.6 GB
download. These are candidate external data, not proof of source-disjointness
or representative deployment performance. WaveFake is CC-BY-SA 4.0; check
the separate reference data terms and provenance before use.

Prepared `deepfense/config/experiments/odss_epoch9_control.yaml` for a
one-epoch continuation from the epoch-8 control. Verified it differs from the
epoch-8 config only in experiment name and total epochs, and that the source
checkpoint is an epoch-8 boundary checkpoint with learning rate 0.00003 and
corrected-score best EER 0.270105. Training was not started.

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe train.py `
  --config .\deepfense\config\experiments\odss_epoch9_control.yaml `
  --resume .\outputs\ODSS_Epoch8_Control_BS10_LR3e5_20261124_191308\best_model.pth
```

If epoch 9 does not improve the monitored single-crop EER, use the new run's
`ckpts/latest.pth` to compare it with epoch 8 on validation. Do not select or
tune a threshold on the independent evaluation data.

### 2026-11-25 — Evaluate epoch-9 control

The epoch-9 control run
`outputs/ODSS_Epoch9_Control_BS10_LR3e5_20261125_073819` resumed from the
epoch-8 best checkpoint and completed at step 21,031. Training loss was
0.4681, and its single-crop validation EER improved from 0.2701 to 0.2617.
Both `best_model.pth` and `ckpts/latest.pth` contain epoch-9 boundary weights.

Evaluated the epoch-9 checkpoint on validation using both ordinary and
multi-crop modes. All 4,513 prediction rows, labels, and finite scores were
checked against the validation metadata; ACC, F1 and EER were independently
recomputed from exported logits. Epoch-8 results were checked the same way.

| Model and mode | EER | ACC | F1 | Genuine rejected at ~5% spoof acceptance |
| --- | ---: | ---: | ---: | ---: |
| Epoch 8, single crop | 0.2701 | 0.7348 | 0.7212 | 1,070/1,655 (64.65%) |
| Epoch 9, single crop | 0.2617 | 0.7465 | 0.7327 | 1,001/1,655 (60.48%) |
| Epoch 8, multi-crop | 0.2484 | 0.7611 | 0.7464 | 995/1,655 (60.12%) |
| Epoch 9, multi-crop | 0.2411 | 0.7673 | 0.7520 | 966/1,655 (58.37%) |

Each operating point accepted 142/2,858 spoof clips (4.97%). Thresholds were
selected separately on the same validation split, with the strict score `>`
rule; epoch-9 single-crop and multi-crop thresholds were approximately
1.49919266 and 1.38668495, respectively. Epoch-9 single-crop minDCF rose from
0.9415 to 0.9815, despite improvements in EER and the selected operating
point. These results are in-sample, clips sharing source IDs are correlated,
and independent source-disjoint evaluation remains necessary. The test split
was not used and no inference threshold was changed.

### 2026-11-25 — Prepare Colab training

Added `notebooks/odss_colab.ipynb` and `docs/colab_odss.md` for moving a
snapshot of the current source, ODSS audio and metadata, and the epoch-9
checkpoint to Colab. The notebook prepares either the epoch-10 control or a
new WavLM-base + Nes2Net control, validates split IDs and paths, runs a GPU
preflight, writes checkpoints to Drive, and optionally evaluates validation.
Training and evaluation require explicit confirmation in the notebook.
Neither Colab training nor a full local training run was started.

Changed standalone and training-time validation to move attention masks to
the same device as audio, as training already does. A CUDA regression test
passed for both validation paths. Nine scoring/device tests, two inference
tests and seven checkpoint tests passed. Prepared `source_snapshot.zip` and
verified that it includes current source changes while excluding checkpoints
and audio.

The notebook's config and preflight cells ran locally with real ODSS data:
epoch-10 control used the epoch-9 checkpoint and batches of 10 train/8 val;
WavLM used pretrained weights and batches of 2 train/2 val. Both produced
finite losses and backward completed without updating weights. The WavLM
full-batch preflight and the notebook itself remain untested on a Colab GPU.
The evaluation cell's saved operating-point counts were checked using the
existing epoch-8 validation predictions, without rerunning the test split.

The pretrained Wav2Vec2 and WavLM Hugging Face configurations both enable
internal time masking in training mode by default, even with frozen weights.
The existing epoch-9 model therefore used this masking despite having no
waveform augmentation. The epoch-10 continuation preserves that behavior;
the new WavLM control explicitly disables internal SpecAugment. Verified the
loaded WavLM configuration and GPU preflight with the setting disabled, and
added a passing test that the override does not change the wrapper's default.
This difference must be considered when comparing the two runs.

### 2026-11-25 — Prepare local epoch-10 fallback

Colab could not assign a server, so prepared
`deepfense/config/experiments/odss_epoch10_control.yaml` for the local GPU.
It matches the epoch-9 control except for the experiment name and total epoch
count. The epoch-9 best checkpoint was verified at an epoch boundary with
corrected scores and learning rate 0.00003. A real-batch GPU preflight loaded
it strictly and produced finite train and validation losses with batch sizes
10 and 8; backward completed without updating weights. Training was not
started.

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe train.py `
  --config .\deepfense\config\experiments\odss_epoch10_control.yaml `
  --resume .\outputs\ODSS_Epoch9_Control_BS10_LR3e5_20261125_073819\best_model.pth
```

Epoch 9 took roughly three hours including validation on the local machine;
actual epoch-10 runtime can vary. If epoch 10 does not improve the monitored
single-crop EER, evaluate the new run's `ckpts/latest.pth` rather than assuming
there is a new best checkpoint.

## Entry template

Append a new section for each meaningful work session:

```markdown
### YYYY-MM-DD — Short task title

**Plan**
- ...

**Implemented / done**
- ...

**Commands and results**
- `command` — outcome

**Open questions / next**
- ...
```
