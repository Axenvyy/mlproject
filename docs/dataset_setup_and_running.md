# Dataset Setup, Training, Testing, and Inference

This guide explains how to obtain audio datasets, connect the audio files to
DeepFense's Parquet metadata, and run training, evaluation, and single-file
inference.

## 1. Understand what is downloaded

DeepFense's Hugging Face dataset downloader downloads **Parquet metadata files**.
Those files describe the samples; they are not necessarily the audio recordings
themselves. Obtain the actual recordings from the dataset's official distribution
and follow its access, license, and usage requirements.

List datasets and download the metadata, for example:

```powershell
deepfense download list-datasets
deepfense download dataset ASVSpoof19 --output-dir .\data
```

The Parquet files will be placed under `.\data\ASVSpoof19\`. The available
filenames depend on the dataset repository; inspect the downloaded directory
and use the exact split filenames in your config. Dataset repositories commonly
provide train, development/validation, and evaluation/test metadata.

## 2. Store the audio locally

Extract or copy the actual audio files to a stable location. For example:

```text
data/
  ASVSpoof19/
    audio/                 # the downloaded/extracted recordings
      ...                  # retain the dataset's directory structure
    ASVSpoof19_train.parquet
    ASVSpoof19_dev.parquet
    ASVSpoof19_eval.parquet
```

The `audio` directory name is just an example. You can store audio elsewhere;
what matters is that every audio path in a Parquet row resolves to a real file.
Do not rename or flatten the source directory tree unless you also update the
Parquet paths to match.

## 3. Check and align Parquet paths

The standard dataset loader requires `path` and `label` columns. `ID` is useful
for tracking predictions, and `dataset_name` identifies the source dataset in
reports. Labels must match the configured label map (the usual values are
`bonafide` and `spoof`).

For each row, the `path` column should be either:

- an **absolute path** to an audio file on this machine; or
- a **relative path** under a configured `root_dir`.

For relative paths, set `root_dir` to the directory that contains the path
tree. For example, if the Parquet path is `train/LA/LA_T_000001.flac`, the
matching file must be at:

```text
<root_dir>/train/LA/LA_T_000001.flac
```

Use ordinary relative paths without a leading slash. DeepFense joins those
paths to `root_dir`; absolute paths are used as-is. The audio files are opened
when samples are loaded, so a valid Parquet file alone does not confirm that
the audio paths are valid.

You can inspect a metadata file and check its paths before training:

```python
from pathlib import Path
import pandas as pd

parquet = Path(r"data\ASVSpoof19\ASVSpoof19_train.parquet")
audio_root = Path(r"data\ASVSpoof19\audio")
df = pd.read_parquet(parquet)

print(df[["ID", "path", "label"]].head())
missing = [
    str(path)
    for path in df["path"]
    if not (Path(path) if Path(path).is_absolute() else audio_root / path).is_file()
]
print(f"{len(missing)} missing audio files")
print(missing[:10])
```

If files are missing, compare the Parquet `path` values with the extracted
directory structure. Correct the `root_dir`, move/extract audio to match, or
write a corrected copy of the metadata with paths that match where the files
actually live. For a dataset with a special protocol format, the corresponding
script under `deepfense/config/parquets/` can generate metadata from the
protocol and audio tree; review its configured input and output paths before
running it.

## 4. Create a dataset config

Create a YAML file such as `config/asvspoof19.yaml`. Point each split at its
Parquet file and use the same local audio root for its relative paths:

```yaml
exp_name: "ASVSpoof19_Wav2Vec2_Nes2Net"
output_dir: "./outputs"
seed: 42

data:
  sampling_rate: 16000
  label_map:
    bonafide: 1
    spoof: 0

  train:
    dataset_type: "StandardDataset"
    dataset_names: ["ASVSpoof19"]
    parquet_files: ["./data/ASVSpoof19/ASVSpoof19_train.parquet"]
    root_dir: "./data/ASVSpoof19/audio"
    batch_size: 16
    shuffle: true
    base_transform:
      - type: "pad"
        max_len: 64600
        random_pad: false
        pad_type: "repeat"

    # Optional: augmentations are applied to the training split only.
    # augment_transform:
    #   - type: "rawboost"
    #     noise_ratio: 0.4
    #     algo: 5

  val:
    dataset_type: "StandardDataset"
    dataset_names: ["ASVSpoof19"]
    parquet_files: ["./data/ASVSpoof19/ASVSpoof19_dev.parquet"]
    root_dir: "./data/ASVSpoof19/audio"
    batch_size: 16
    base_transform:
      - type: "pad"
        max_len: 64600
        random_pad: false
        pad_type: "repeat"

  test:
    dataset_type: "StandardDataset"
    dataset_names: ["ASVSpoof19"]
    parquet_files: ["./data/ASVSpoof19/ASVSpoof19_eval.parquet"]
    root_dir: "./data/ASVSpoof19/audio"
    batch_size: 16
    base_transform:
      - type: "pad"
        max_len: 64600
        random_pad: false
        pad_type: "repeat"

model:
  type: "StandardDetector"
  frontend:
    type: "wav2vec2"
    args:
      source: "huggingface"
      ckpt_path: "facebook/wav2vec2-xls-r-300m"
  backend:
    type: "Nes2Net"
    args:
      input_dim: 1024
      pool: mean
  loss:
    - type: "CrossEntropy"
      weight: 1.0
      embedding_dim: 1024
      n_classes: 2
      class_weights: [0.1, 0.9]

training:
  trainer: "StandardTrainer"
  epochs: 10
  device: "cuda"
  num_workers: 4
  monitor_metric: "EER"
  monitor_mode: "min"
  optimizer:
    type: "adam"
    lr: 0.000001
    weight_decay: 0.0001
  metrics:
    ACC: {}
    F1_SCORE: {}
    EER: {}
```

Adjust the model's frontend/backend dimensions and training settings if you
change components. For CPU-only machines, set `training.device` to `"cpu"`.
If Parquet paths are already absolute, omit `root_dir`.

## 5. Train

From the repository root, run either the installed CLI or the standalone script:

```powershell
deepfense train --config .\config\asvspoof19.yaml
```

```powershell
python train.py --config .\config\asvspoof19.yaml
```

Training requires the train and validation Parquet files and their referenced
audio. The run creates a timestamped directory under `output_dir`, containing
the resolved config and logs, metrics, plots, and checkpoints. Metric
improvements produce snapshots named
`ckpts\ckpt_epochNNN_stepNNNNNN.pth` and update `best_model.pth` in the run
directory. Set `training.checkpoint_every_steps` to a positive number to also
write a rolling `ckpts\latest.pth` after that many optimizer steps and at each
epoch end; it is overwritten on subsequent saves. The ODSS experiment configs
use 500 steps. A periodic checkpoint resumes at the next batch in the same
epoch; shuffled sample order is reproduced, but random cropping and other
stochastic augmentations are sampled again.

To resume from the rolling checkpoint:

```powershell
python train.py --config .\config\asvspoof19.yaml --resume .\outputs\ASVSpoof19_Wav2Vec2_Nes2Net_YYYYMMDD_HHMMSS\ckpts\latest.pth
```

Use the actual run directory and checkpoint filename. Do not type a placeholder
such as `<latest-checkpoint>` literally.
Resuming creates a new timestamped output directory for the resumed process;
the checkpoint you pass remains in the original run directory and is copied to
the new run's `ckpts\latest.pth` before training continues.

## 6. Test a checkpoint

Testing uses the `data.test` split in the same config:

```powershell
deepfense test --config .\config\asvspoof19.yaml --checkpoint .\outputs\ASVSpoof19_Wav2Vec2_Nes2Net_YYYYMMDD_HHMMSS\best_model.pth
```

Or:

```powershell
python test.py --config .\config\asvspoof19.yaml --checkpoint .\outputs\ASVSpoof19_Wav2Vec2_Nes2Net_YYYYMMDD_HHMMSS\best_model.pth
```

The test command reports overall and per-dataset metrics and saves result and
prediction files alongside the checkpoint. Make sure the test Parquet and its
audio paths are available before running.

## 7. Infer on audio files

`simple.infer.py` runs clip-level inference on one or more audio files. It does
not use the dataset Parquet files; pass the audio paths directly. The config
and checkpoint must describe the same model:

```powershell
python simple.infer.py .\data\example.wav `
  --config .\config\asvspoof19.yaml `
  --checkpoint .\outputs\ASVSpoof19_Wav2Vec2_Nes2Net_YYYYMMDD_HHMMSS\best_model.pth
```

Pass multiple files, a glob, or a text/CSV manifest with one path per line:

```powershell
python simple.infer.py .\incoming\one.wav .\incoming\two.flac --config .\config\asvspoof19.yaml --checkpoint .\outputs\ASVSpoof19_Wav2Vec2_Nes2Net_YYYYMMDD_HHMMSS\best_model.pth
python simple.infer.py --manifest .\incoming\files.txt --config .\config\asvspoof19.yaml --checkpoint .\outputs\ASVSpoof19_Wav2Vec2_Nes2Net_YYYYMMDD_HHMMSS\best_model.pth --json
```

The default mode resamples audio to the configured sampling rate and uses the
configured padding length when present. Inference is for the clip-level
`StandardDetector`.

For the epoch-8 ODSS checkpoint, experimental multi-crop inference is opt-in:

```powershell
.\.venv\Scripts\python.exe simple.infer.py .\data\example.wav `
  --config .\outputs\ODSS_Epoch8_Control_BS10_LR3e5_20261124_191308\config.yaml `
  --checkpoint .\outputs\ODSS_Epoch8_Control_BS10_LR3e5_20261124_191308\best_model.pth `
  --multi-crop --json
```

Replace the example audio path with a real file. This mode uses the validation
loader's `target_sr` (16 kHz by default) and deterministic repeat-padding
window. Clips longer than the window use first, middle and last crops, with
their class logits averaged; shorter clips are repeat-padded and evaluated
once. JSON results include `crop_count`. The mode requires mono,
unshuffled `StandardDataset` validation preprocessing with only deterministic
repeat padding, and a single binary CrossEntropy loss with bonafide label 1.
An explicit `--max-len` must equal the validation window.

For two-class losses, `--threshold` applies to the softmax bonafide
probability, with `>=` classified as real; the unchanged default is 0.5.
It is **not** the logit-difference score shown in the output or the
validation diagnostic's strict `>` threshold. No experimental threshold is
automatically applied. Multi-crop results and any operating threshold need
confirmation on fresh source-disjoint labeled data; 0.5 does not guarantee
5% spoof acceptance.

## Troubleshooting checklist

- The Parquet file exists, is readable, and contains `path` and `label`.
- Every label is covered by `data.label_map`.
- Every `path` resolves to an existing audio file, either directly or under
  that split's `root_dir`.
- The train, validation, and test config entries point to the intended splits.
- The checkpoint and config supplied to test/inference belong to the same
  model architecture.
- Dataset audio has been obtained separately when the Hub download provided
  only metadata.

See [the Hugging Face Hub guide](07_huggingface_hub.md) for available datasets
and model downloads, and [the CLI reference](cli_reference.md) for command
options.
