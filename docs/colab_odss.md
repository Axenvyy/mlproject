# ODSS experiments on Google Colab

This workflow runs the repository's existing training and evaluation scripts.
The notebook prepares either the epoch-10 Wav2Vec2 control or a new frozen
WavLM-base + Nes2Net control. Both use random training crops and no waveform
augmentation. The WavLM run disables the frontend's internal SpecAugment
masking and starts a new detector; it does not resume the Wav2Vec2 checkpoint.
The epoch-10 continuation deliberately preserves the baseline's existing
frontend behavior: although its weights are frozen, it runs in training mode
and its pretrained configuration enables internal time masking. Thus the
frontend and internal masking differ between these two runs.

## 1. Prepare a source snapshot

The local worktree contains changes that a GitHub clone would not contain.
A `source_snapshot.zip` was prepared in the repository root. Review the
files and data before uploading them to your own Drive. To recreate it after
source changes, run the following from the repository root in PowerShell.
It includes untracked Python and YAML files under `deepfense` and `tests`, but
not datasets, checkpoints, `.venv`, or outputs:

```powershell
@'
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

raw = subprocess.check_output([
    "git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
    "--", "deepfense", "tests",
])
files = {Path(p.decode("utf-8")) for p in raw.split(b"\0") if p}
files = {p for p in files if p.suffix.lower() in {".py", ".yaml", ".yml"}}
files.update(map(Path, ["train.py", "test.py", "pyproject.toml", "README.md"]))
missing = [str(p) for p in files if not p.is_file()]
if missing:
    raise FileNotFoundError(f"Snapshot files missing: {missing}")
with ZipFile("source_snapshot.zip", "x", ZIP_DEFLATED) as archive:
    for path in sorted(files):
        archive.write(path, path.as_posix())
print(f"Created source_snapshot.zip with {len(files)} files")
'@ | .\.venv\Scripts\python.exe -
```

The command refuses to overwrite an existing `source_snapshot.zip`. Use a
new name or move the existing ZIP if you need another snapshot. The notebook
uses the name `source_snapshot.zip` in Drive.

## 2. Upload inputs

Create `My Drive/DeepFenseODSS` in your Google Drive and upload:

| Drive location | Local source |
| --- | --- |
| `source_snapshot.zip` | The ZIP created above |
| `odss.zip` | `downloaded_datasets/odss.zip` |
| `metadata/odss_train.parquet` | `D:\DeepFenseData\ODSS\odss_train.parquet` |
| `metadata/odss_val.parquet` | `D:\DeepFenseData\ODSS\odss_val.parquet` |
| `metadata/odss_test.parquet` | `D:\DeepFenseData\ODSS\odss_test.parquet` |
| `epoch9_best_model.pth` | `outputs/ODSS_Epoch9_Control_BS10_LR3e5_20261125_073819/best_model.pth` |

Use the ODSS archive already downloaded for this project: it contains an
`odss/` directory. Check Drive quota before uploading: the archive is about
2.4 GB and the epoch-9 checkpoint about 380 MB; run checkpoints require
additional space. The notebook extracts audio locally rather than reading
thousands of files from Drive.

## 3. Run the notebook

1. In Colab, use **File > Upload notebook** to open
   [`odss_colab.ipynb`](../notebooks/odss_colab.ipynb), and select a GPU
   runtime. Mount your Drive when prompted.
2. Choose `EXPERIMENT = 'epoch10_control'` or `'wavlm_control'`. The first
   resumes the epoch-9 checkpoint for one epoch; the second trains from
   pretrained WavLM-base weights for up to 10 epochs.
3. Keep `CONFIRM_TRAINING = False` and run the setup and preflight cells.
   The preflight checks actual train/validation batches, loss and gradients.
   It downloads pretrained model weights on first use and does not update
   model weights. If it runs out of GPU memory, do not launch training.
4. Once ready, set `CONFIRM_TRAINING = True`, rerun the settings cell, then
   run the training cell without changing the validated paths or experiment.
   Outputs, logs, saved config and rolling
   checkpoints are written under `My Drive/DeepFenseODSS/outputs`. Run one
   experiment at a time; paid GPU usage can consume compute units.
5. To resume an interrupted run, start a new runtime and set
   `RESUME_CHECKPOINT` to that experiment's Drive `ckpts/latest.pth`. Use the
   same experiment and configuration. Training creates a new run directory;
   stochastic cropping is not restored bit-for-bit.
6. To evaluate, set `EVALUATE_RUN` to the completed run and enable
   `CONFIRM_EVALUATION`. The notebook evaluates single and multi-crop on
   validation, reports EER and the in-sample 5% spoof-acceptance diagnostic,
   and saves predictions. If epoch 10 did not improve the prior best EER,
   select `ckpts/latest.pth` rather than `best_model.pth` to evaluate epoch 10.

Each runtime is temporary. Colab GPU type, availability, runtime lifetime and
cost vary, including on paid plans; consult the
[Colab FAQ](https://research.google.com/colaboratory/faq.html). The source-ID
check is not a speaker-disjointness check. Reusing the validation set for
model and threshold selection does not prove generalization: evaluate the
selected model and fixed threshold on fresh, source-disjoint data before
deployment. Do not tune against the test split.
