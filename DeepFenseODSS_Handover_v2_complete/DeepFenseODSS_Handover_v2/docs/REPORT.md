# ODSS Deepfake-Audio Detection with DeepFense

**Attribution, evaluation protocol, and a cross-vocoder artifact investigation**

Date: 2026-11-29<br>
Codebase: `DeepFenseODSS/source_snapshot` (DeepFense 0.2.2, editable install)<br>
Hardware: NVIDIA RTX 4060 Laptop (8 GB), PyTorch 2.8.0+cu128, Python 3.12<br>
Companion documents: `EXPERIMENT_PLAN.md` and the `PROGRESS_*.md` files referenced throughout

---

## Contents

| § | Section | Role |
|---|---|---|
| 1 | Executive summary | — |
| 2 | Objectives | — |
| 3 | Dataset: ODSS | — |
| 4 | DeepFense: architecture and pipeline | — |
| 5 | Experimental methodology | — |
| 6 | Baseline | reference point |
| 7 | Controlled attribution study | **primary result** |
| 8 | The exploratory branch and the anomaly | motivation for §9 |
| 9 | The suspected leak: audit and verdict | **primary result** |
| 10 | What is the project's best model? | synthesis |
| 11 | Limitations | — |
| 12 | Lessons learned | — |
| 13 | Reproducibility | — |
| A | Exploratory branch: technical details | appendix |
| B | Validation-EER trajectories | appendix |
| C | Metric glossary | appendix |

---

## 1. Executive summary

- We ran a **controlled benchmark of nine training runs** on the ODSS deepfake-speech
  dataset using DeepFense's modular frontend/backend/loss framework, leaving the framework's
  core semantics untouched.
- The **baseline** (frozen wav2vec2-base + Nes2Net, 177 k trainable parameters) reaches
  **23.99 % test EER** (minDCF 0.8977) and rejects **61.9 %** of genuine speakers at a 5 %
  spoof-acceptance point (1,025 / 1,655). That is not operationally usable.
- A **controlled 2×2 attribution study** (wav2vec2 vs WavLM × Nes2Net vs AASIST) shows that
  the **decision backend dominates**: swapping Nes2Net → AASIST improves test EER by
  **16.6 pp** at wav2vec2 and **6.8 pp** at WavLM. The frontend effect is backend-dependent
  (+7.6 pp for WavLM at Nes2Net, −2.2 pp at AASIST).
- The strongest pretrained-SSL model, **wav2vec2-base + AASIST**, reaches **7.38 % test EER**
  (minDCF 0.4041; 10.2 % FRR at 5 % FAR) — a **69 % relative** EER reduction over the baseline.
- **The central finding is methodological, not architectural.** An exploratory handcrafted
  branch (described in §8 and Appendix A) produced a suspiciously perfect 0.85 % test EER.
  Instead of optimising it, we investigated why.
- **No data leakage exists** (IDs and filenames are disjoint across splits; no format,
  duration or metadata shortcut). The problem is a **dataset-specific shortcut**: ODSS
  contains only two 2020-era vocoders, and the model learns their spectral signature.
- **A leave-one-vocoder-out control** degrades the same model from 0.0075 → **0.0986**
  (held-out FastPitch/HiFiGAN) and 0.0097 → **0.1795** (held-out VITS); FRR at 5 % FAR rises
  from 0 % to **20.5 % / 47.6 %**. Perturbation and occlusion tests agree: the cue is
  broadband, high-SNR, and collapses to chance at 10 dB SNR.
- Practical conclusion: the 0.85 % figure must be reported as a *within-ODSS,
  both-systems-seen* result. The defensible cross-system comparison requires running the SSL
  reference under the same protocol, which is the recommended next experiment.

---

## 2. Objectives

1. Reproduce and freeze a baseline on ODSS, so later comparisons are anchored.
2. **Attribute performance to architecture components** rather than changing many factors at
   once: frontend (wav2vec2 vs WavLM) and backend (Nes2Net vs AASIST), holding everything
   else fixed.
3. **Establish an evaluation protocol that distinguishes detection from dataset artifacts**,
   and apply it to every model that looks unusually good.
4. Exploratory (secondary): test whether a handcrafted, non-pretrained pipeline can be
   competitive, as a sanity check on the value of SSL pretraining. This branch is documented
   in Appendix A; it is deliberately not the focus of this report.

---

## 3. Dataset: ODSS

### 3.1 Why this dataset

ODSS was already present in the project workspace and was the dataset used by the existing
notebook and baseline checkpoints, so it was the natural anchor for a controlled study. Its
design is convenient for analysis: every natural recording is paired with one or two TTS
renditions of the same utterance, which makes per-utterance and per-system comparisons
possible. That same design later turned out to be the project's central limitation — only two
vocoders are present, and both are from the same 2020-era generation.

### 3.2 Composition

Path grammar:

```
<system>/<source_corpus>/<speaker_or_shard>/<utterance>.wav
```

Examples:

```
natural/hifi-tts/6670/atlanticnarratives2_11_thomas_0034.wav        # bonafide
vits/hifi-tts/6670/atlanticnarratives2_11_thomas_0034.wav           # spoof
fastpitch-hifigan/hifi-tts/6670/atlanticnarratives2_11_thomas_0034.wav
```

The metadata parquet has four columns: `ID`, `path`, `label` (`bonafide` / `spoof`),
`dataset_name` (always `ODSS`).

### 3.3 Statistics (all 30,025 files measured)

| Split | Files | Hours | Spoof | Bonafide | Unique source IDs |
|---|---|---|---|---|---|
| Train | 21,026 | 18.29 | 13,304 | 7,722 | 7,722 |
| Validation | 4,513 | 3.92 | 2,858 | 1,655 | 1,655 |
| Test | 4,486 | 3.92 | 2,831 | 1,655 | 1,655 |
| **Total** | **30,025** | **26.13** | 18,993 | 11,032 | — |

Class balance in train is **63.3 % spoof / 36.7 % bonafide**.

Duration (seconds):

| Label | Mean | Std | Median | 95th pct |
|---|---|---|---|---|
| Bonafide | 2.96 | 0.94 | 2.59 | 4.55 |
| Spoof | 3.23 | 1.08 | 2.90 | 5.27 |

All files are **16 kHz, mono, PCM_16**. There is no codec, reverb, replay or background-noise
diversity.

Source corpora (train): `hifi-tts` 7,992; `openslr-es` 4,665; `vctk` 4,280; `hui-acg` 4,089.
Systems (train): `natural` 7,722; `vits` 7,722; `fastpitch-hifigan` 5,582.

### 3.4 ID semantics (important)

`ID` identifies the **source utterance**, not the file: the natural recording and its TTS
versions share an ID. Hence 21,026 train rows have only 7,722 unique IDs. An ID appearing in
two splits would be content leakage, so split integrity is checked on IDs, not just paths.
Verified: **zero ID overlap** between train/val, train/test and val/test, and **zero basename
overlap**.

### 3.5 Sampling methods

- **Split sampling**: the train/val/test split is predefined by the dataset's parquet files.
  We never re-split or resampled; all comparisons use the same rows.
- **Loader sampling**: shuffling with a seeded, *resumable* sampler (seed 42, per-epoch
  permutation). This makes a mid-epoch checkpoint resume reproduce the same batch order.
- **Padding / cropping**: waveforms are repeat-padded to 64,600 samples (4.04 s at 16 kHz).
  Training uses a **random pad offset** (the only augmentation in the control recipe);
  validation and test use deterministic padding.
- **Imbalance handling**: weighted cross-entropy with class weights `[0.79, 1.43]`
  (inverse frequency), **not** oversampling or resampling.
- **Evaluation sampling**: single 4.04 s window, or **multi-crop** — first, middle and last
  4.04 s windows with logit averaging.
- No speaker-balanced sampling; the split is taken as given.

### 3.6 Dataset limitations that shape the conclusions

1. **Only two spoof systems**, both from the 2020-era VITS / FastPitch+HiFiGAN family. Any
   architecture can learn "vocoder X vs human", which is not the same as spoofing detection.
2. **Clean, high-SNR audio.** No noise, codec or replay conditions, so a model is free to
   rely on fragile spectral detail.
3. **Natural and generated audio come from different processing pipelines**, so pipeline
   differences are perfectly correlated with the label.
4. Spoof clips are slightly longer on average (3.23 s vs 2.96 s), a weak but real cue.

---

## 4. DeepFense: architecture and pipeline

### 4.1 Design philosophy

DeepFense is a **registry-based modular framework**. Every component is registered under a
string key and assembled from YAML:

```
FRONTEND_REGISTRY   wav2vec2, wavlm, hubert, mert, eat, aut_qwen, clap, mfcc
BACKEND_REGISTRY    AASIST, Nes2Net, ECAPA_TDNN, RawNet2, TCM, MLP, Pool
LOSS_REGISTRY       CrossEntropy, ASoftmax, AMSoftmax, OCSoftmax
DETECTOR_REGISTRY   StandardDetector
```

Registration is a class decorator (`@register_frontend("mfcc")`), activated by importing the
module in the package `__init__.py`. Adding a component therefore requires **one new file plus
one import line** — no changes to the trainer, data pipeline or CLI.

### 4.2 Component contracts

| Component | Input | Output | Notes |
|---|---|---|---|
| Frontend | waveform `[B, T]` | features `[B, T', C]` | may be frozen pretrained or handcrafted |
| Backend | frontend features | embedding `[B, E]` | owns pooling |
| Loss | embedding + labels | scalar loss | also owns the classification head and `get_score` |
| Detector | waveform `[B, T]` | dict: `embeddings`, `logits`, `scores`, `probs` | wires the three together |

Two conventions matter:

- Backends are **shape-agnostic by contract** but not in practice. Nes2Net transposes
  `[B,T,C] → [B,C,T]` for 1-D convolutions; AASIST expects `[B,T,C]` and projects to 128
  channels before a 2-D encoder.
- The **loss owns the classifier**. `CrossEntropy` contains `nn.Linear(embedding_dim, 2)` and
  exposes `get_score = logit[bonafide] − logit[spoof]`, so scores and training logits cannot
  drift apart.

### 4.3 Detector and scoring

`ModularDetector.forward` returns

```python
{ "embeddings": backend(frontend(x)),
  "logits":     loss.get_logits(embeddings),   # [B, 2]
  "scores":     loss.get_score(embeddings),    # [B]  = logit[1] - logit[0]
  "probs":      softmax(logits) }
```

`compute_loss` reuses the precomputed logits to avoid a second head evaluation. Checkpoints
record a `score_version` (`cross_entropy_logit_difference_v1`); on resume, the trainer refuses
to compare a best metric computed under a different scoring convention, which prevents silently
invalid model selection.

### 4.4 Data pipeline

```
parquet (ID, path, label) → StandardDataset → transforms (pad/repeat) → collate
        → ResumableSampler (seeded, per-epoch) → DataLoader (workers=4)
```

The dataset resamples to 16 kHz, downmixes to mono, and pads with `pad_type: repeat`.
`resume_enabled` (set when `checkpoint_every_steps > 0`) switches the sampler to a resumable
variant so that a checkpoint at batch *k* resumes at batch *k+1* with the same permutation.

### 4.5 Training loop

`StandardTrainer` implements:

- epoch loop with a tqdm progress bar and periodic running-loss logs;
- one validation pass per epoch, metrics from a registry (`ACC`, `F1_SCORE`, `EER`, `minDCF`);
- **rolling checkpoint every 500 optimizer steps** (`latest.pth`), and a `best_model.pth`
  whenever the monitored metric improves;
- **early stopping** with patience 3 on validation EER;
- **resume** from any checkpoint, restoring model, optimizer, global step and (optionally)
  batch position;
- per-epoch metric JSONs and `plots/trend_*.png`;
- no AMP, no LR scheduler, no gradient clipping in these runs.

### 4.6 Evaluation

`test.py` supports single-crop and multi-crop evaluation, writes per-dataset predictions, and
computes metrics on the whole split and per dataset. For multi-crop it evaluates the first,
middle and last 4.04 s windows and **averages logits** per utterance before scoring, which
reduces variance from padding and from where the spoof artifact happens to fall.

We additionally compute a **5 % FAR operating point** from the predictions: threshold chosen so
that 5 % of spoof scores exceed it, then report the genuine-rejection rate (FRR). This is an
in-sample diagnostic, labelled as such, and used to express practical usability.

### 4.7 How we used it

- One YAML per experiment under `experiments/`, with the model, data, optimizer and metric
  blocks.
- A thin runner, `~/deepfense-local/run_experiment.py`, wraps four operations:
  `preflight` (build model, one forward/backward on a train and val batch, assert finite
  loss/shapes), `train` (invoke `train.py`, record the timestamped run directory),
  `eval` (val single + multi-crop + prediction integrity check), `test` (held-out test +
  operating point).
- A watcher, `watch_progress.py`, tails `train.log` and appends per-epoch and every-250-batch
  progress to a markdown document, so long runs are documented live.
- Runs were launched with `setsid nohup` so they survive the session, and training was
  **resumed** where useful (baseline epoch 10, the 15-epoch continuation).

---

## 5. Experimental methodology

### 5.1 Controls

- **One factor at a time.** Candidates 1–3 form a 2×2 over frontend and backend.
- **Frozen frontends.** SSL weights are never updated, so the trainable parameter counts are
  177 k (Nes2Net) and 414 k (AASIST).
- **Fixed seed** 42, fixed split, fixed loss and class weights, fixed evaluation.
- **Model selection on validation only.** The test split was evaluated once per frozen run.
- **Preflight before every run**, to catch shape/registry errors without burning GPU hours.

### 5.2 Metrics

| Metric | Definition |
|---|---|
| EER | threshold where false-accept rate equals false-reject rate |
| minDCF | minimum normalised detection cost with `Pspoof=0.05, Cmiss=Cfa=1` |
| ACC | accuracy at the EER threshold |
| F1 | macro F1 |
| FRR @5 % FAR | fraction of genuine rejected when 5 % of spoofs are accepted |
| Score | `logit[bonafide] − logit[spoof]` |

EER and minDCF are threshold-free, which is why they are the primary selection metrics; FRR at
a fixed FAR is reported to make the numbers operationally meaningful.

### 5.3 Hyperparameters

| Run family | Frontend | Backend | LR | WD | BS | Epochs | Trainable params |
|---|---|---|---|---|---|---|---|
| Baseline | wav2vec2-base (frozen) | Nes2Net | 3e-5 | 1e-4 | 10 | 10 | 177,290 |
| Cand 1 | WavLM-base (frozen) | AASIST | 1e-4 | 1e-4 | 10 | 10 | 414,474 |
| Cand 2 | wav2vec2-base (frozen) | AASIST | 1e-4 | 1e-4 | 10 | 10 | 414,474 |
| Cand 3 / 3b | WavLM-base (frozen) | Nes2Net | 3e-5 | 1e-4 | 10 | 10 / 15 | 177,290 |
| Exploratory (App. A) | handcrafted | SE-ResNet | 3e-4 | 1e-4 | 32 | 12 | 2,972,520–2,972,874 |
| LOSO (App. A) | handcrafted | SE-ResNet | 3e-4 | 1e-4 | 32 | 12 | 2,972,874 |

All use Adam, early stopping patience 3 on validation EER, checkpoints every 500 steps, and
weighted CrossEntropy with class weights `[0.79, 1.43]`.

### 5.4 Compute

| Family | Throughput | Wall time |
|---|---|---|
| SSL + Nes2Net/AASIST | ~3.2 batches/s, ~11–12 min/epoch | ~2 h per 10-epoch run |
| Handcrafted + CNN | ~9.8 batches/s, ~67 s/epoch | 9–15 min per 12-epoch run |

Total compute for the project is approximately **10 GPU-hours** on the 4060 Laptop.

---

## 6. Baseline

Frozen `facebook/wav2vec2-base` → Nes2Net → weighted CE, LR 3e-5, 10 epochs. The epoch-10
control resumes the epoch-9 checkpoint and trains/validates one more epoch.

| Split / mode | EER | minDCF | ACC | F1 |
|---|---|---|---|---|
| Val single | 0.2459 | 0.9282 | 0.7671 | 0.7459 |
| Val multi | 0.2271 | 0.9247 | 0.7806 | 0.7585 |
| **Test single** | **0.2399** | **0.8977** | **0.7662** | **0.7469** |

At the 5 % FAR operating point the baseline rejects **61.9 %** of genuine speakers
(1,025 / 1,655): it is barely better than a coin flip operationally. This is the reference the
rest of the study improves on.

---

## 7. Controlled attribution study (2×2)

### 7.1 Design

|  | Nes2Net (LR 3e-5) | AASIST (LR 1e-4) |
|---|---|---|
| wav2vec2-base | baseline | cand 2 |
| WavLM-base | cand 3 | cand 1 |

Within a row, the frontend changes and everything else is fixed. Within a column, the backend
changes (but the LR changes with it, because 3e-5 was tuned for Nes2Net and 1e-4 for a
from-scratch graph backend). Frontend contrasts are therefore clean; backend contrasts include
the LR change.

### 7.2 Results (held-out test)

| Model | EER | minDCF | ACC | F1 | FRR @5 % FAR |
|---|---|---|---|---|---|
| w2v2 + Nes2Net (baseline) | 0.2399 | 0.8977 | 0.7662 | 0.7469 | 61.9 % |
| w2v2 + AASIST (cand 2) | **0.0738** | **0.4041** | **0.9307** | **0.9254** | **10.2 %** |
| WavLM + AASIST (cand 1) | 0.0961 | 0.5044 | 0.8934 | 0.8794 | 15.3 % |
| WavLM + Nes2Net (cand 3) | 0.1638 | 0.6780 | 0.8308 | 0.8232 | 32.9 % |

### 7.3 Findings

1. **The backend dominates.** Nes2Net → AASIST improves EER by **16.6 pp** at wav2vec2
   (0.2399 → 0.0738) and **6.8 pp** at WavLM (0.1638 → 0.0961). The decision head, not the SSL
   frontend, is the lever.
2. **The frontend effect is backend-dependent.** WavLM is **7.6 pp better** than wav2vec2 at
   Nes2Net but **2.2 pp worse** at AASIST. There is a frontend×backend interaction; there is no
   uniformly better SSL model here.
3. **Training dynamics differ by architecture.** Candidate 1 peaks at epoch 7 and then overfits
   (train loss 0.199, val loss 0.313). Candidate 2 is noisier — val-loss spikes at epochs 3, 6,
   8 and 10 — and peaks at epoch 9. LR 1e-4 is slightly hot for wav2vec2 features.
4. **The best SSL model is candidate 2** at 7.38 % EER, 0.4041 minDCF and 10.2 % FRR.

### 7.4 Budget continuation (candidate 3b)

Candidate 3 was still improving monotonically at epoch 10, so it was resumed for five more
epochs with an unchanged recipe.

| | EER | minDCF | ACC | F1 | FRR @5 % FAR |
|---|---|---|---|---|---|
| Cand 3, 10 epochs | 0.1638 | 0.6780 | 0.8308 | 0.8232 | 32.9 % |
| Cand 3b, 15 epochs | **0.1498** | 0.6824 | **0.8622** | **0.8511** | **29.8 %** |

The extra budget bought **1.4 pp EER**, with gains decelerating to ~0.3 pp/epoch. Undertraining
explains only a small part of the 7.6 pp gap to AASIST, and minDCF actually got slightly worse
(EER and calibration decoupled). Extension beyond 15 epochs was judged not worth the compute.

### 7.5 Interpretation

The practical recipe that emerges is: **keep a frozen SSL frontend, spend the effort on the
decision backend**. AASIST's spectro-temporal graph attention plus its 160-d readout is a much
better fit for anti-spoofing than Nes2Net's nested 1-D Res2Net at this data scale, and it is
cheap to train (≈0.5 M trainable parameters).

---

## 8. The exploratory branch and the anomaly

As a secondary check on whether SSL pretraining was necessary at all, we built a fully
from-scratch pipeline: a handcrafted time-frequency frontend and a small squeeze-excite ResNet
(technical details in Appendix A). It was not intended to be the project's main contribution.

It produced **0.85 % test EER, 0.0427 minDCF, and zero genuine rejections at 5 % FAR** — 8.7×
better than the best SSL model, from 2.97 M parameters and no pretraining.

Two facts made that result implausible rather than impressive:

1. **Removing phase barely mattered.** The magnitude-only variant already reached 1.3 % EER, so
   the gain was not attributable to the interesting part of the design.
2. **The gap to the SSL models was far larger than any architecture effect measured elsewhere**
   in the study, including the entire 2×2 matrix.

A gain that size demanded an explanation, so the branch was frozen and the model was put through
the artifact protocol in §9 instead of being tuned further.

---

## 9. The suspected leak: audit, diagnosis and verdict

### 9.1 Terminology

- **Data leakage**: the same utterance/content appears in train and test.
- **Shortcut / spurious cue**: a signal property that is perfectly correlated with the label
  *within the dataset* but does not generalise.

### 9.2 Leakage audit

| Check | Result | Verdict |
|---|---|---|
| ID overlap train∩val / train∩test / val∩test | 0 / 0 / 0 | no content leakage |
| Basename overlap across splits | 0 | no duplication |
| Audio format | 16 kHz mono PCM_16 for both labels | not a format shortcut |
| Duration | 2.96 s vs 3.23 s, heavily overlapping; AUC 0.414 (spoof longer) | weak cue |
| 10 global audio statistics (RMS, peak, crest, noise floor, silence fraction, centroid, HF ratio, flatness, ZCR, dynamic range) | best single-feature AUC **0.71** (silence fraction); RMS 0.52 | no trivial shortcut |
| EER by source corpus | 0.0052–0.0128 | not one corpus |
| EER by TTS system | VITS 0.0097, FastPitch 0.0075 | uniform |
| Multi-crop vs single-crop | 0.0096 vs 0.0097 | not a padding artifact |

**No data leakage was found.** The split is clean, and no metadata feature separates the
classes.

### 9.3 Perturbation sweep (full test split)

| Condition | EER | ACC | minDCF |
|---|---|---|---|
| Clean | **0.0085** | 0.9920 | 0.0427 |
| Low-pass 8 kHz (removes >4 kHz) | 0.1480 | 0.7882 | 0.6830 |
| Low-pass 4 kHz (removes >2 kHz) | 0.2307 | 0.7624 | 0.8803 |
| White noise, 10 dB SNR | 0.4496 | 0.3689 | 0.9965 |
| White noise, 0 dB SNR | 0.4984 | 0.3689 | 0.9993 |
| Gain −20 dB | 0.1003 | 0.8957 | 0.5548 |

- A large share of the evidence is in **4–8 kHz**, the classic vocoder anti-imaging region.
- **10 dB noise destroys the detector** although speech remains fully intelligible.
- A **pure gain change** costs 12× EER, even though per-utterance CMVN should make the frontend
  gain-invariant. Root cause: `log(mel + 1e-6)` — at −20 dB the epsilon floor is relatively
  100× larger, distorting quiet bands, and CMVN amplifies the distortion. This is a genuine
  frontend defect.

### 9.4 Occlusion

Replace a slice of the frontend output with its temporal mean.

| Occlusion | EER | Δ vs clean |
|---|---|---|
| Bands 0–16 | 0.0762 | 9.0× |
| Bands 16–32 | 0.0562 | 6.6× |
| Bands 32–48 | 0.1293 | 15.3× |
| Bands 48–64 | 0.1075 | 12.7× |
| Phase channel | 0.0181 | 2.1× |
| Delta channels | 0.1540 | 18.2× |
| Log-mel channel | 0.2156 | 25.5× |
| All bands flattened | 0.5027 | chance (sanity check) |

**No single band carries the decision.** Flattening any one 16-band block costs 6–15× EER, so
the cue is **broadband** — a spectral-envelope difference, not a narrow artifact.

### 9.5 Leave-one-TTS-system-out (the decisive test)

Train and validate on natural + one vocoder, test on natural + the other. The held-out system
never appears in training or validation, so checkpoint selection cannot peek.

| Run | Same-system val (control) | Held-out-system test | FRR @5 % FAR |
|---|---|---|---|
| Held-out FastPitch (train: natural + VITS) | 0.0278 | **0.0986** | 20.5 % (340/1,655) |
| Held-out VITS (train: natural + FastPitch) | 0.0035 | **0.1795** | 47.6 % (787/1,655) |

Key comparison — same test rows, same architecture, only the presence of the target system in
training differs:

| Test rows | System seen | System held out | Degradation |
|---|---|---|---|
| natural + FastPitch | 0.0075 | 0.0986 | **13.2×** |
| natural + VITS | 0.0097 | 0.1795 | **18.6×** |

Both LOSO models fit the seen systems in ~4 epochs (train loss 0.029 while validation loss
rises), the signature of memorising a system signature. Same-system held-out validation stays
at 0.0035–0.0278, so this is not underfitting or a split error.

### 9.6 Mechanism and verdict

**No data leak. A dataset-specific shortcut.**

The model reads a **broadband, high-SNR spectral texture** that separates each vocoder from
natural speech. It is not phase-specific (the magnitude-only variant already gets 1.3 %), not
metadata, not duration, not one narrow band. Because ODSS contains only two vocoders, and
because the control recipe used **no augmentation**, the shortcut is perfectly correlated with
the label and the network has no pressure to learn anything else.

Evidence chain:

```
in-distribution 0.0085
   → cross-vocoder 0.0986 / 0.1795          (primary evidence)
   → 10 dB noise = chance                   (fragile, high-SNR cue)
   → 4 kHz low-pass = 0.23                  (cue in 4–8 kHz)
   → occlusion = broadband                  (not a single artifact)
   → no leakage / no metadata / duration    (not a data bug)
   → fits seen systems in ~4 epochs         (system memorisation)
```

Per the pre-registered interpretation guide (EER > 0.20 = fingerprint; 0.05–0.15 = partial
transfer), FastPitch sits in partial transfer and VITS is close to fingerprint-only.

### 9.7 Recommendations for the dataset

1. **Add systems.** A benchmark whose spoofs come from two vocoders cannot distinguish
   "detects spoofing" from "detects this vocoder".
2. **Add conditions.** Codec, noise, reverb and replay would break brittle high-SNR cues and
   make results operationally meaningful.
3. **Report cross-system numbers by default**, at minimum a leave-one-system-out row.
4. **Use augmentation** (band-limit, noise, gain) in the training recipe; its absence is what
   let the shortcut dominate.

---

## 10. What is the project's best model?

There are two defensible answers, and they are different.

**Best pretrained-SSL model: candidate 2 (wav2vec2-base + AASIST)** — 7.38 % EER,
0.4041 minDCF, 10.2 % FRR, and no known dataset shortcut.

**Best in-distribution score: the exploratory branch** — 0.85 % EER, 0.0427 minDCF, 0 % FRR —
but that number is a within-ODSS, both-systems-seen result (§9), so it is not a like-for-like
improvement.

| | Cand 2 (SSL + AASIST) | Exploratory (App. A) |
|---|---|---|
| Test EER | 0.0738 | **0.0085** |
| Test minDCF | 0.4041 | **0.0427** |
| Test ACC | 0.9307 | **0.9920** |
| Test F1 | 0.9254 | **0.9914** |
| FRR @5 % FAR | 10.2 % | **0.0 %** |
| Trainable parameters | 414,474 | 2,972,874 |
| Total parameters | ~94.8 M (frozen SSL) | 2.97 M |
| Pretraining | wav2vec2-base | none |
| Training time | ~2 h | ~15 min |
| Held-out FastPitch | not measured | 0.0986 |
| Held-out VITS | not measured | 0.1795 |

The honest statement is: **candidate 2 is the best model whose result is not explained by a
single-dataset shortcut; the exploratory branch has the best raw number but only within the
distribution it was trained on.** Running candidate 2 under the same leave-one-vocoder-out
protocol is the single most valuable follow-up, and it is the only way to close this comparison.

---

## 11. Limitations

1. **Single dataset, single protocol.** All conclusions are conditioned on ODSS's clean,
   two-vocoder design; they do not establish state of the art on ASVspoof-style benchmarks.
2. **One seed per configuration.** No seed sweep, so differences below ~0.5 pp EER should be
   treated as noise.
3. **Different LRs across backend columns**, so backend contrasts include the LR change.
4. **The 5 % FAR points are in-sample diagnostics**, not independently validated thresholds.
5. **Candidate 2 has not been run under LOSO**, so the cross-system ranking of SSL vs
   handcrafted is unresolved.
6. **Frozen frontends** mean the SSL encoders were not adapted to the domain; unfreezing or
   partial fine-tuning could change the attribution.
7. **No augmentation** in the control recipe, which is itself part of why the shortcut was
   available.

---

## 12. Lessons learned

- **The backend is the lever.** A good decision head on frozen SSL features bought 16.6 pp EER;
  changing the SSL model bought ≤7.6 pp and was backend-dependent.
- **Near-perfect EER is a red flag, not a result.** The correct reflex is a cross-system and
  perturbation test before celebrating. Here the headline dropped by 13–19×.
- **Ablations must isolate one factor.** Removing phase changed almost nothing; the occlusion
  sweep showed a broadband cue; only LOSO proved it was system-specific.
- **Frozen SSL features normalise away low-level cues**; handcrafted spectrograms preserve them.
  That is why a small CNN can beat a 95 M-parameter encoder on a dataset whose labels correlate
  with a pipeline artifact.
- **Dataset diversity is a property of the benchmark, not the model.** Two vocoders is not
  enough to distinguish "detects spoofing" from "detects this vocoder".
- **Evaluate the evaluation.** The most valuable artefact this project produced is not a
  checkpoint but the protocol in §9, which turned a misleading result into a defensible one.

---

## 13. Reproducibility

### Configurations

```
experiments/wavlm_base_aasist_e10.yaml
experiments/wav2vec2_base_aasist_e10.yaml
experiments/wavlm_base_nes2net_e10.yaml
experiments/wavlm_base_nes2net_e15_cont.yaml
experiments/phase_mfcc_seresnet_phase_e12.yaml       (Appendix A)
experiments/phase_mfcc_seresnet_mag_e12.yaml         (Appendix A)
experiments/loso_heldout_fastpitch_e12.yaml          (Appendix A / §9)
experiments/loso_heldout_vits_e12.yaml               (Appendix A / §9)
```

### Run directories

```
outputs/ODSS_Colab_Epoch10_Control_20261125_215922                    baseline
outputs/ODSS_WavLM_Base_AASIST_E10_20261125_225946                    cand 1
outputs/ODSS_Wav2Vec2_Base_AASIST_E10_20261126_230557                 cand 2 (best SSL)
outputs/ODSS_WavLM_Base_Nes2Net_E10_20261128_121045                   cand 3
outputs/ODSS_WavLM_Base_Nes2Net_E15_Cont_20261129_001720              cand 3b
outputs/ODSS_PhaseMFCC_SEResNet_Phase_E12_20261129_014717             exploratory (App. A)
outputs/ODSS_PhaseMFCC_SEResNet_Mag_E12_20261129_020218               exploratory (App. A)
outputs/ODSS_PhaseMFCC_SEResNet_LOSO_heldout_fastpitch_...             LOSO
outputs/ODSS_PhaseMFCC_SEResNet_LOSO_heldout_vits_...                  LOSO
```

Each run contains `best_model.pth`, `ckpts/`, `train.log`, `config.yaml`,
`results/metrics_epoch*.json`, `plots/`, and val/test directories with `results.json`,
`results/predictions/ODSS_predictions.txt` and `operating_point_5pct.json`.

Selected checkpoints:

| Model | Best epoch | Global step |
|---|---|---|
| Baseline | 10 | 23,134 |
| Cand 1 (WavLM + AASIST) | 7 | 14,721 |
| Cand 2 (w2v2 + AASIST) | 9 | 18,927 |
| Cand 3 (WavLM + Nes2Net) | 10 | 21,030 |
| Cand 3b (15 epochs) | 15 | 31,545 |
| Exploratory, magnitude | 5 | 3,290 |
| Exploratory, phase | 9 | 5,922 |
| LOSO FastPitch | 4 | 1,932 |
| LOSO VITS | 4 | 1,664 |

### Commands

```bash
# preflight
cd ~/deepfense-local
./venv/bin/python run_experiment.py preflight --config <yaml>

# train (optionally --resume <checkpoint>)
./venv/bin/python run_experiment.py train --config <yaml>

# validation (single + multi-crop) and held-out test
./venv/bin/python run_experiment.py eval --run <run_dir>
./venv/bin/python run_experiment.py test --run <run_dir>

# artifact diagnostics
./venv/bin/python diag_artifacts.py --config <yaml> --checkpoint <ckpt> \
    --conditions clean,lp8k,lp4k,noise10,noise0,gain_m20 \
    --occlusions band0_16,band16_32,band32_48,band48_64,ch_phase,ch_delta,ch_logmel,all_bands
```

### Supporting documents

```
docs/EXPERIMENT_PLAN.md                  design, matrices, findings
docs/PROGRESS_wavlm_base_aasist.md       cand 1 full log
docs/PROGRESS_wav2vec2_base_aasist.md    cand 2 full log
docs/PROGRESS_wavlm_base_nes2net.md      cand 3 / 3b full log
docs/PROGRESS_phase_mfcc_seresnet.md     exploratory branch full log
docs/PROGRESS_artifact_analysis.md       perturbation/occlusion study
docs/PROGRESS_loso_generalization.md     cross-system study
docs/REPORT.md                           this document
```

---

## Appendix A — Exploratory branch: technical details

This appendix records the design for completeness. It is not a recommended direction on the
evidence of §9.

### A.1 Frontend

A four-channel time-frequency image per utterance:

| Channel | Content |
|---|---|
| 0 | log-mel spectrogram (64 bands), per-utterance CMVN |
| 1 | first temporal delta of channel 0 |
| 2 | second temporal delta of channel 0 |
| 3 | mel-band **modified group delay**, gated per band |

Group delay is the negative frequency derivative of phase:

```
tau(w) = -dphi/dw = (Xr*Yr + Xi*Yi) / |X|^(2*gamma)
```

where `X` is the STFT and `Y` is the STFT under the **time-weighted window** `n·w[n]` (one extra
FFT). We use `gamma = 0.5`, scale by `n_fft/8`, remove the per-band temporal mean, and bound
with `tanh`. The mel filterbank is applied to the group-delay spectrum to obtain one value per
mel band.

A **learnable band gate** `sigma(g)` (one logit per mel band, initialised at `sigma(2)=0.88`)
multiplies the phase channel. Output: `[B, 4, 64, 404]`, or `[B, 3, 64, 404]` without phase.

### A.2 Backend

```
input BN
stem conv 3x3, stride (2,1), 32 ch → BN → ReLU
stage 1: 2 × BasicBlock(32),  stride 1
stage 2: 2 × BasicBlock(64),  stride 2
stage 3: 2 × BasicBlock(128), stride 2
stage 4: 2 × BasicBlock(256), stride 2
stats pooling (mean ⊕ std over F,T) → 512
Linear 512→256 → BN → ReLU → Dropout(0.3)
```

Each block is two 3×3 convolutions with a projection shortcut and squeeze-excite channel
attention. Total **2,972,874 parameters** (2,972,520 without the phase channel; the 354-
parameter difference is exactly the extra stem input channel, the extra input-BN statistics and
the 64 band gates).

### A.3 Results

| Run | Best epoch | Val EER (single / multi) | Test EER | Test minDCF | Test ACC | Test F1 | FRR @5 % FAR |
|---|---|---|---|---|---|---|---|
| Magnitude (3 ch) | 5 | 0.0144 / 0.0109 | 0.0132 | 0.0738 | 0.9737 | 0.9721 | 0.18 % |
| **+ phase (4 ch)** | 9 | **0.0097 / 0.0096** | **0.0085** | **0.0427** | **0.9920** | **0.9914** | **0.00 %** |

Phase ablation (the two runs differ by one input channel):

| Metric | Magnitude | + phase | Δ |
|---|---|---|---|
| Test EER | 0.0132 | 0.0085 | **−0.47 pp (−36 % relative)** |
| Test minDCF | 0.0738 | 0.0427 | −0.031 |
| Test ACC | 0.9737 | 0.9920 | +1.83 pp |

Phase is a real but **secondary** gain: magnitude alone already reaches 1.3 %, so the
spectrogram-CNN pipeline is the dominant effect.

### A.4 The band gates did not learn to gate

Final `sigma(band_gate)`: min 0.673, max 0.862, mean 0.808; **no band below 0.5**. Eight-band
block means: 0.85, 0.83, 0.81, 0.80, 0.79, 0.81, 0.80, 0.78.

The model kept phase across the whole spectrum rather than suppressing unreliable bands. Two
likely causes: (a) the per-channel input BatchNorm partly renormalises a constant per-band
scale away, so only the *shape* across bands survives; (b) phase was useful everywhere, so there
was no pressure to gate. The mechanism is **unproven**, not disproven; a per-band affine after
the input BN or a sparsity penalty would be needed to test it properly.

### A.5 Training instability

Both runs show severe validation-loss spikes while EER keeps improving: the phase model hit
val loss **8.87** at epoch 4 (ACC 0.40) before recovering to 0.0275 at epoch 9. EER and
cross-entropy decouple — ranking survives while calibration collapses. Adam 3e-4 without
warm-up is too hot for a BN-heavy CNN; 1e-4 or a short warm-up would be cleaner.

---

## Appendix B — validation-EER trajectories

Per-epoch validation EER (best epoch in bold). The baseline log covers only its resumed epoch.

| Run | E1 | E2 | E3 | E4 | E5 | E6 | E7 | E8 | E9 | E10 | E11 | E12 | E13 | E14 | E15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | — | — | — | — | — | — | — | — | 0.2617 | **0.2459** | | | | | |
| Cand 1 | 0.2375 | 0.1626 | 0.1294 | 0.1161 | 0.1088 | 0.1086 | **0.0942** | 0.0992 | 0.0997 | 0.0948 | | | | | |
| Cand 2 | 0.2779 | 0.1800 | 0.1516 | 0.0986 | 0.0948 | 0.1130 | 0.0900 | 0.0822 | **0.0773** | 0.1070 | | | | | |
| Cand 3 | 0.3239 | 0.2943 | 0.2489 | 0.2302 | 0.2096 | 0.1952 | 0.1848 | 0.1790 | 0.1722 | **0.1662** | | | | | |
| Cand 3b | | | | | | | | | | | 0.1589 | 0.1613 | 0.1582 | 0.1522 | **0.1505** |
| Exploratory (mag) | 0.0563 | 0.0381 | 0.0297 | 0.0206 | **0.0144** | 0.0224 | 0.0180 | 0.0175 | | | | | | | |
| Exploratory (phase) | 0.2344 | 0.0465 | 0.0430 | 0.1167 | 0.0193 | 0.0388 | 0.0175 | 0.0441 | **0.0097** | 0.0115 | 0.0164 | 0.0186 | | | |
| LOSO FastPitch | 0.0598 | 0.0610 | 0.0326 | **0.0278** | 0.0423 | 0.0610 | 0.0532 | | | | | | | | |
| LOSO VITS | 0.0357 | 0.0126 | 0.1837 | **0.0035** | 0.0199 | 0.0158 | 0.0108 | | | | | | | | |

The volatility (e.g. phase epoch 4 = 0.1167, LOSO VITS epoch 3 = 0.1837) is the calibration
instability discussed in Appendix A.5. It is why early stopping and best-checkpoint selection
matter more here than in a stable training regime.

---

## Appendix C — metric glossary

| Term | Meaning |
|---|---|
| EER | Equal Error Rate: the operating point where false-accept and false-reject rates are equal. Threshold-free; lower is better; 0.5 = chance for balanced classes. |
| minDCF | Minimum normalised detection cost, with spoof prior 0.05 and unit miss/false-alarm costs. Threshold-free; lower is better. |
| FRR @5 % FAR | Fraction of genuine speakers rejected when the threshold is set so 5 % of spoofs are accepted. Operational usability. |
| ACC / F1 | Accuracy and macro F1 at the EER threshold. |
| LOSO | Leave-one-system-out: hold out an entire TTS/vocoder system from training. |
| Shortcut | A cue correlated with the label only because of how the dataset was built. |
| Leakage | Train/test contamination via shared utterances, speakers or files. |
| CMVN | Per-utterance cepstral mean-variance normalisation. |
| MGD | Modified group delay, a phase-derived feature. |
