# Project Manifest — ODSS / DeepFense

Date: 2026-11-29
Purpose: inventory of every document, configuration, script, log and run artifact produced
during this project, so the work can be archived or handed over.

Total on disk: approximately **17 GB** of run artifacts, **8.9 MB** of logs, and **~1.4 MB**
of documents/configs/figures.

---

## 1. Reports (primary deliverables)

| File | Size | Description |
|---|---|---|
| `docs/DeepFense_ODSS_Report.pdf` | 477 KB, 15 pp | Main report: paradigms, competitive landscape, dataset, experiments, best candidate, evaluation protocol, MFCC branch, vocoder-stamping verdict |
| `docs/DeepFense_ODSS_Report.md` | 26 KB | Editable source of the main report |
| `docs/REPORT.pdf` | 519 KB, 23 pp | Detailed technical report: full 2×2 study, all candidates, artifact investigation, appendices |
| `docs/REPORT.md` | 37 KB | Editable source of the detailed report |

## 2. Design and progress documents

| File | Description |
|---|---|
| `docs/EXPERIMENT_PLAN.md` | Candidate matrix, hyperparameters, 2×2 results, findings, decision gates |
| `docs/PROGRESS_wavlm_base_aasist.md` | Candidate 1 (WavLM + AASIST): per-epoch log, val/test, operating points |
| `docs/PROGRESS_wav2vec2_base_aasist.md` | Candidate 2 (wav2vec2 + AASIST, best SSL): full log and attribution |
| `docs/PROGRESS_wavlm_base_nes2net.md` | Candidate 3 and the 15-epoch continuation: full log, ablation, interpretation |
| `docs/PROGRESS_phase_mfcc_seresnet.md` | Exploratory phase-MFCC + SE-ResNet branch: 6a/6b, gate analysis, caveat |
| `docs/PROGRESS_artifact_analysis.md` | Perturbation and occlusion study, leakage audit, verdict |
| `docs/PROGRESS_loso_generalization.md` | Leave-one-vocoder-out design, results, consequences |
| `docs/HANDOVER.md` | **Transfer guide**: findings, timeline, bundles, reproduction steps, gotchas |
| `docs/RESULTS_SUMMARY.md` | All runs in one table with run-directory names |
| `docs/RESULTS_SUMMARY.csv` | Same table, machine-readable |
| `docs/MANIFEST.md` | This inventory |

## 3. Figures and document tooling

| File | Description |
|---|---|
| `docs/figures/architecture.png` | Frozen-encoder pipeline schematic |
| `docs/figures/best_candidate_epochs.png` | Candidate 2 validation EER and loss vs epoch |
| `docs/figures/vocoder_gap.png` | In-distribution vs held-out-vocoder EER |
| `docs/tools/make_figures.py` | Regenerates the three figures from the metric values |
| `docs/tools/render_report.py` | Renders the report markdown to HTML for Chrome print-to-PDF |

## 4. Experiment configurations

| File | Purpose |
|---|---|
| `experiments/wav2vec2_base_aasist_e10.yaml` | Candidate 2 (best SSL) |
| `experiments/wavlm_base_aasist_e10.yaml` | Candidate 1 |
| `experiments/wavlm_base_nes2net_e10.yaml` | Candidate 3 |
| `experiments/wavlm_base_nes2net_e15_cont.yaml` | Candidate 3b (epochs 11–15, resumed) |
| `experiments/phase_mfcc_seresnet_phase_e12.yaml` | Exploratory branch, phase on |
| `experiments/phase_mfcc_seresnet_mag_e12.yaml` | Exploratory branch, magnitude only |
| `experiments/loso_heldout_fastpitch_e12.yaml` | Cross-vocoder: FastPitch held out |
| `experiments/loso_heldout_vits_e12.yaml` | Cross-vocoder: VITS held out |

Derived data splits for the cross-vocoder runs (under `experiments/loso/`):

```
heldout_fastpitch_{train,val,test}.parquet
heldout_vits_{train,val,test}.parquet
```

## 5. Code added to DeepFense

| File | Description |
|---|---|
| `source_snapshot/deepfense/models/frontends/phase_mfcc.py` | Phase-aware MFCC frontend, registered as `phase_mfcc` |
| `source_snapshot/deepfense/models/backends/se_resnet.py` | Squeeze-excite ResNet backend, registered as `SE_ResNet` |
| `source_snapshot/deepfense/models/frontends/__init__.py` | +1 import line |
| `source_snapshot/deepfense/models/backends/__init__.py` | +1 import line |

The same four files are mirrored byte-identically in
`/home/arch/deepfense-local/deepfense-project/deepfense/`, because training imports that
tree while the editable install points at `source_snapshot/`.

## 6. Experiment automation

Under `/home/arch/deepfense-local/`:

| File | Description |
|---|---|
| `run_experiment.py` | Preflight / train / eval / test wrapper; supports `--resume` and validates predictions against the run's own split |
| `watch_progress.py` | Tails `train.log` and appends per-epoch and every-250-batch progress to a markdown doc |
| `diag_artifacts.py` | Perturbation sweep and feature occlusion diagnostics |
| `diag_bands.py` | Per-band feature analysis (pre-CMVN note in the artifact doc) |
| `run_phase_mfcc.sh` | Sequential 6b → 6a launcher with watchers |
| `run_loso.sh` | Sequential cross-vocoder launcher with watchers |
| `run_epoch10.py`, `test_epoch10.py` | Baseline epoch-10 resume and test helpers (from the earlier baseline phase) |

## 7. Logs

`/home/arch/deepfense-local/logs/` — **44 files, 8.9 MB**, including:

- `*_train.out` — full stdout of each training run (the largest, up to 2 MB, is the WavLM +
  AASIST run)
- `*_eval.out`, `*_test.out` — validation and test output, including per-utterance metrics
- `*_watch.out` — watcher startup/termination records
- `diag_6b.{out,json}` — perturbation/occlusion results for the exploratory model
- `diag_bands_6b.{out,json}` — per-band analysis (invalidated by CMVN; documented as such)

Every run directory also contains its own authoritative `train.log` and `test.log`, so the
central log folder is a convenience mirror, not the only copy.

## 8. Run artifacts

Each run directory contains `best_model.pth`, `ckpts/` (rolling checkpoints every 500
steps), `train.log`, `config.yaml`, `results/metrics_epoch*.json`, `plots/`, and
val/test directories with `results.json`, per-utterance predictions and
`operating_point_5pct.json`.

| Directory | Purpose | Best epoch | Size |
|---|---|---|---|
| `ODSS_Epoch9_Control_BS10_LR3e5_20261125_073819` | Baseline training, epochs 1–9 | 9 | 1.1 GB |
| `outputs/ODSS_Colab_Epoch10_Control_20261125_215922` | Baseline epoch 10 (resumed) | 10 | 1.1 GB |
| `outputs/ODSS_WavLM_Base_AASIST_E10_20261125_225946` | Candidate 1 | 7 | 3.3 GB |
| `outputs/ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557` | Candidate 2 (best SSL) | 9 | 3.6 GB |
| `outputs/ODSS_WavLM_Base_Nes2Net_E10_20261128_121045` | Candidate 3 | 10 | 4.3 GB |
| `outputs/ODSS_WavLM_Base_Nes2Net_E15_Cont_20261129_001720` | Candidate 3b | 15 | 2.2 GB |
| `outputs/ODSS_PhaseMFCC_SEResNet_Phase_E12_20261129_014717` | Exploratory, phase on | 9 | 276 MB |
| `outputs/ODSS_PhaseMFCC_SEResNet_Mag_E12_20261129_020218` | Exploratory, magnitude | 5 | 242 MB |
| `outputs/ODSS_PhaseMFCC_SEResNet_LOSO_heldout_fastpitch_E12_20261129_022204` | Cross-vocoder | 4 | 173 MB |
| `outputs/ODSS_PhaseMFCC_SEResNet_LOSO_heldout_vits_E12_20261129_022839` | Cross-vocoder | 4 | 173 MB |

Total: approximately **16.5 GB**.

### 8.1 Prepared checkpoint folder

`best_checkpoints/` (2.0 GB) contains one renamed `best_model.pth` per experiment, plus
`README.md`, `checkpoints.csv` and `SHA256SUMS.txt`:

| File | Experiment | Epoch | Test EER |
|---|---|---|---|
| `baseline_w2v2-nes2net_e10.pth` | baseline | 10 | 23.99 % |
| `cand1_wavlm-aasist_e7.pth` | candidate 1 | 7 | 9.61 % |
| `cand2_w2v2-aasist_e9.pth` | candidate 2 (recommended) | 9 | 7.38 % |
| `cand3_wavlm-nes2net_e10.pth` | candidate 3 | 10 | 16.38 % |
| `cand3b_wavlm-nes2net_e15.pth` | candidate 3b | 15 | 14.98 % |
| `cand6a_phasemfcc-mag_seresnet_e5.pth` | exploratory 6a | 5 | 1.32 % |
| `cand6b_phasemfcc-phase_seresnet_e9.pth` | exploratory 6b (not generalisable) | 9 | 0.85 % |
| `loso_fastpitch_e4.pth` | LOSO, FastPitch held out | 4 | 9.86 % |
| `loso_vits_e4.pth` | LOSO, VITS held out | 4 | 17.95 % |

All nine hashes verify with `sha256sum -c`, and each loads with
`torch.load(path, weights_only=False)`.

## 9. Environment

- Python 3.12 virtual environment: `/home/arch/deepfense-local/venv`
- PyTorch 2.8.0+cu128, torchaudio 2.8, CUDA 12.8
- NVIDIA RTX 4060 Laptop, 8 GB
- DeepFense 0.2.2, editable install

## 10. Not created or not modified

- **Notebooks.** The only notebook is the pre-existing
  `/home/arch/Documents/odss_colab.ipynb` (mtime 2026-11-25 20:58, before the experiment
  work). It was not edited; all training was driven by YAML configurations and the scripts
  above, deliberately, so runs would not depend on notebook state.
- **Dataset.** `odss/` and the metadata parquet folder are inputs, not deliverables.
- **DeepFense core.** Trainer, data pipeline, detector and CLI are unchanged; only the two
  modules and their import lines were added.

## 11. Suggested archive

Two ready-made archives sit in the project root:

| Archive | Size | Contents |
|---|---|---|
| `DeepFenseODSS_Handover_v1.tar.gz` | 2.0 MB (3.0 MB extracted) | docs, configs, the two new modules, scripts, metadata parquets |
| `DeepFenseODSS_Handover_v2_complete.tar.gz` | 7.4 MB (23 MB extracted) | v1 plus the full DeepFense framework, exact dependency pins, per-run logs/results/predictions, artefact diagnostics and the original notebook |

Both point at `docs/HANDOVER.md`. Neither contains the ODSS audio or model checkpoints;
`docs/HANDOVER.md` §4 explains what to add (366 MB + 35 MB for the two key checkpoints).

To build the minimal bundle manually (~3 MB):

```
docs/
experiments/*.yaml
experiments/loso/*.parquet
source_snapshot/deepfense/models/frontends/phase_mfcc.py
source_snapshot/deepfense/models/backends/se_resnet.py
```

For a full reproducibility archive, add the run directories (16.5 GB), or only the
`best_model.pth`, `config.yaml`, `train.log` and `results.json` from each run.
