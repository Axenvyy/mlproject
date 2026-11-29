<div class="cover">
<div class="cover-kicker">Project Report</div>
<h1 class="cover-title">Frozen Self-Supervised Transformers<br>for Audio Deepfake Detection</h1>
<div class="cover-sub">WavLM and wav2vec2 frontends, AASIST backends, and the limits of in-distribution performance on ODSS</div>
<div class="cover-rule"></div>
<table class="cover-meta">
<tr><td>Date</td><td>29 November 2026</td></tr>
<tr><td>Dataset</td><td>ODSS — 30,025 utterances, 26.1 hours</td></tr>
<tr><td>Framework</td><td>DeepFense 0.2.2 (modular frontend / backend / loss)</td></tr>
<tr><td>Hardware</td><td>NVIDIA RTX 4060 Laptop, 8 GB · PyTorch 2.8.0 · CUDA 12.8</td></tr>
<tr><td>Best model</td><td>wav2vec2-base (frozen) + AASIST — 7.38 % test EER</td></tr>
</table>
<div class="cover-abstract">
<div class="cover-abstract-title">Abstract</div>
<p>This report studies audio deepfake detection with frozen self-supervised speech
transformers. A wav2vec2 or WavLM encoder is held fixed and only a small decision
backend is trained, which keeps the parameter budget low and makes controlled
comparisons possible on a single 8 GB GPU. On the ODSS dataset, a controlled
frontend × backend study shows that the choice of backend — AASIST rather than
Nes2Net — dominates, cutting test equal error rate from 23.99 % to 7.38 %. The
report then documents a handcrafted frontend that reached 0.85 % under the same
protocol, and explains why that result was traced to a vocoder-specific spectral
signature rather than to genuine spoofing detection, and why it was therefore not
adopted as the project's best model.</p>
</div>
</div>

## 1. Paradigms in Audio-Based Models in Modern Machine Learning

Audio classification has changed shape twice in the last decade. The first change
moved the field from handcrafted descriptors to learned spectrogram representations.
The second moved it from task-specific encoders to large self-supervised transformers
trained on unlabelled speech. Deepfake detection sits at the intersection of both,
which is why two very different families of systems are competitive today.

### 1.1 From handcrafted features to learned representations

For most of the 2010s, anti-spoofing systems were built on carefully designed
frontends: mel-frequency cepstral coefficients (MFCC), linear-frequency cepstral
coefficients (LFCC), constant-Q cepstral coefficients (CQCC), and phase-derived
descriptors. These were paired with Gaussian mixture models, support vector
machines, or small convolutional networks. The approach is cheap, interpretable and
surprisingly strong on clean benchmarks, and LFCC in particular remains a useful
control because its linear filterbank preserves high-frequency detail that mel
compression discards.

The limitation is that the frontend decides, in advance, which physical cues the
model can see. A representation tuned for speech content may discard exactly the
low-level artifacts — phase incoherence, aliasing, unnatural spectral envelopes —
that reveal a synthesised signal.

### 1.2 Self-supervised speech transformers

Self-supervised models removed the need to choose those cues by hand. wav2vec 2.0
learns from unlabelled audio by masking parts of the latent sequence and predicting
quantised targets; HuBERT does the same with clustered discrete units; WavLM adds
denoising and mixed-speech pretraining together with relative position biases.

All three share a convenient shape. A base model has roughly 95 million parameters,
consumes 16 kHz waveform, and produces 768-dimensional frame features at about 50
frames per second. That is a compact, general-purpose acoustic representation,
trained on thousands of hours of speech, and it transfers well to tasks the
pretraining objective never saw.

### 1.3 The frozen-encoder paradigm

The paradigm this project adopts is simple: **freeze the transformer and train only
a small network on top of its features.**

There are three reasons. First, labelled anti-spoofing data is limited, and a 95
million parameter encoder fine-tuned on twenty thousand utterances overfits quickly.
Second, a frozen encoder gives a stable, reproducible feature space, which makes
architecture comparisons meaningful: if the frontend cannot move, differences come
from the backend. Third, it is cheap: the encoder runs once per batch in inference
mode, and the trainable head can be a few hundred thousand parameters.

The trade-off is real. A frozen representation was optimised for speech content, not
for detecting synthesis, so it may normalise away precisely the low-level cues that
matter. Whether that is a problem is an empirical question, and it is one of the
questions this report answers.

### 1.4 AASIST and the backend renaissance

If the frontend is frozen, the backend carries the modelling burden. Three backends
matter here.

**Nes2Net** treats the frame sequence as a one-dimensional signal and applies nested
Res2Net blocks over channel groups, followed by pooling. It is a strong speaker
embedding architecture and a reasonable, compact sequence model.

**ECAPA-TDNN** combines dilated one-dimensional convolutions with attentive
statistics pooling. It is the workhorse of speaker verification and a natural
baseline for any utterance-level classification task.

**AASIST** is different in kind. It reshapes the frame features into a
spectro-temporal map, builds separate graphs over spectral and temporal nodes, and
mixes them with heterogeneous stacking graph attention. The design assumption is
that spoofing artifacts are localised in *both* time and frequency, and that a graph
over the two axes can capture them better than a purely temporal model. Its readout
produces a 160-dimensional embedding, and with a frozen encoder the whole trainable
component is around half a million parameters.

<figure>
<img src="figures/architecture.png" alt="Frozen encoder pipeline">
<div class="caption">Figure 1 — The frozen-encoder pipeline used throughout this study.
Only the decision backend and the linear classification head receive gradients.</div>
</figure>

### 1.5 Why anti-spoofing is different from recognition

A speech recogniser wants features that are invariant to speaker, channel and
recording condition. A spoof detector wants the opposite: it needs features that are
*sensitive* to how the signal was produced. Those two objectives pull in opposite
directions, which is why a representation that is excellent for recognition is not
automatically excellent for detection, and why backend design and evaluation
protocol matter as much as the encoder.

## 2. The Competitive Landscape and Our Approach

### 2.1 What competitive systems look like

On the standard ASVspoof benchmarks, strong single systems are typically reported in
the low single digits of equal error rate — roughly one to three percent on the 2019
logical-access set — with ensembles and self-supervised frontends pushing lower. On
the newer and more realistic evaluations, such as the 2021 deepfake set or
in-the-wild data, error rates are far higher, often in the high single digits or
double digits, because codec, channel and recording variability dominate.

Those numbers are not directly comparable to ours: the datasets, spoofing conditions
and protocols differ. They do, however, establish the shape of the field. Two
observations are consistent across benchmarks: self-supervised frontends have become
the default, and the strongest systems pair them with an attention-based backend
rather than a linear classifier.

### 2.2 Our constraints

This project ran on a single laptop GPU with 8 GB of memory, one dataset, and a
requirement that every result be reproducible from a configuration file. That rules
out fine-tuning large encoders, large-scale ensembling, and multi-dataset training.
It also makes the frozen-encoder paradigm the natural choice: it fits the hardware,
and it isolates the variable we actually wanted to study — the decision backend.

### 2.3 Our approach

We proceeded in three stages.

First, a **baseline** was frozen: wav2vec2-base with Nes2Net, the recipe already
present in the project. Second, a **controlled 2 × 2 study** varied the frontend
(wav2vec2 or WavLM) and the backend (Nes2Net or AASIST) one factor at a time. Third,
because one experimental branch produced a result that was too good to be plausible,
the project added an **evaluation protocol** — perturbation tests, feature occlusion,
and leave-one-vocoder-out training — to separate genuine detection from dataset
artifacts.

## 3. The Dataset

### 3.1 Composition

ODSS pairs natural speech from four public corpora with synthetic speech from two
text-to-speech systems. Every natural recording is rendered by each system, so the
same utterance appears as one bonafide item and one or two spoof items. The path
encodes the structure directly:

```
<system>/<source_corpus>/<speaker_or_shard>/<utterance>.wav
```

The metadata carries an identifier, a relative path, a binary label, and the dataset
name.

### 3.2 Statistics

| Split | Files | Hours | Spoof | Bonafide |
|---|---|---|---|---|
| Train | 21,026 | 18.29 | 13,304 | 7,722 |
| Validation | 4,513 | 3.92 | 2,858 | 1,655 |
| Test | 4,486 | 3.92 | 2,831 | 1,655 |
| **Total** | **30,025** | **26.13** | 18,993 | 11,032 |

All audio is 16 kHz, mono, 16-bit PCM. Bonafide clips average 2.96 seconds and spoof
clips 3.23 seconds, with heavily overlapping distributions. Train is 63.3 % spoof.
The four source corpora — HiFi-TTS, OpenSLR-ES, VCTK and Hui-ACG — are balanced
across splits, and the two synthesis systems contribute 7,722 (VITS) and 5,582
(FastPitch + HiFiGAN) training files respectively.

The identifier denotes the **source utterance**, not the file. The natural recording
and its synthetic versions therefore share an identifier: 21,026 training rows
correspond to 7,722 identifiers. We verified that identifiers and filenames are
disjoint across the three splits, which rules out the most common form of leakage.

### 3.3 Sampling

The split is predefined by the dataset and was never re-drawn. Training shuffles with
a seeded, resumable sampler, so a checkpoint can be resumed mid-epoch without
changing the batch order. Waveforms are repeat-padded to 64,600 samples, or 4.04
seconds; training uses a random pad offset as its only augmentation, while validation
and test use deterministic padding. Class imbalance is handled by weighting the
cross-entropy loss rather than resampling. Evaluation uses either a single 4.04
second window or three windows — first, middle and last — with logit averaging.

### 3.4 Limitations that shape the conclusions

Three properties of ODSS matter for everything that follows. It contains only two
synthetic systems, both from the same generation. It is clean: no codec, noise,
reverberation or replay conditions. And the natural and synthetic audio come from
different processing pipelines, so any pipeline difference is perfectly correlated
with the label. These are not defects of the dataset for its intended purpose, but
they bound what a model trained on it can be said to have learned.

## 4. The Experiments

### 4.1 The 2 × 2 design

The central experiment varies two factors while holding everything else fixed: the
frontend (wav2vec2-base or WavLM-base, both frozen) and the backend (Nes2Net or
AASIST). Within a row, only the frontend changes. Within a column, only the backend
changes, although the learning rate moves with it because the two backends have
different training requirements.

|  | Nes2Net (LR 3e-5) | AASIST (LR 1e-4) |
|---|---|---|
| wav2vec2-base | baseline | candidate 2 |
| WavLM-base | candidate 3 | candidate 1 |

Everything else is shared: seed 42, batch size 10, Adam with weight decay 1e-4, ten
epochs with early stopping, weighted cross-entropy, and the same train, validation
and test splits. Model selection uses validation EER only; the test split is
evaluated once, after training.

### 4.2 Results

| Model | Test EER | minDCF | Accuracy | F1 | FRR at 5 % FAR |
|---|---|---|---|---|---|
| wav2vec2 + Nes2Net | 23.99 % | 0.8977 | 0.766 | 0.747 | 61.9 % |
| **wav2vec2 + AASIST** | **7.38 %** | **0.4041** | **0.931** | **0.925** | **10.2 %** |
| WavLM + AASIST | 9.61 % | 0.5044 | 0.893 | 0.879 | 15.3 % |
| WavLM + Nes2Net | 16.38 % | 0.6780 | 0.831 | 0.823 | 32.9 % |

### 4.3 What the matrix says

The backend is the dominant factor. Replacing Nes2Net with AASIST cuts test EER by
16.6 percentage points at wav2vec2 and by 6.8 points at WavLM. The frontend effect,
by contrast, depends on the backend: WavLM is 7.6 points better with Nes2Net and
2.2 points worse with AASIST. There is an interaction, not a universally better
encoder.

That result is useful beyond this dataset. It says that, with a frozen encoder, the
place to spend modelling effort is the decision head — the component that turns
frame features into an utterance-level judgement.

We also extended the weakest cell for five additional epochs. WavLM + Nes2Net
improved from 16.38 % to 14.98 % test EER, with gains decelerating to about 0.3
points per epoch. Undertraining explains only a small part of the gap to AASIST.

## 5. Our Best Candidate: wav2vec2-base + AASIST

### 5.1 Architecture

A frozen `facebook/wav2vec2-base` encoder produces 768-dimensional frame features at
50 frames per second. A linear projection maps them to 128 channels, and AASIST
builds spectral and temporal graphs from the resulting spectro-temporal map. Six
residual convolution blocks with squeeze-excite, two graph attention layers, and four
heterogeneous stacking layers combine into a 160-dimensional embedding. A single
linear layer, inside the cross-entropy loss, maps that embedding to two logits.

The trainable budget is **414,474 parameters**; the encoder's 95 million parameters
are frozen. The model trains in about two hours on the 8 GB GPU, at roughly three
batches per second.

### 5.2 Results

The best checkpoint is epoch 9, selected on validation EER.

| Metric | Validation | Test |
|---|---|---|
| EER | 7.73 % | **7.38 %** |
| minDCF | 0.4696 | **0.4041** |
| Accuracy | 0.9275 | **0.9307** |
| F1 | 0.9220 | **0.9254** |
| Loss | 0.1815 | 0.1745 |
| FRR at 5 % FAR | 11.2 % (single) | **10.2 %** |

The held-out test score is marginally better than validation, which indicates that
selection did not overfit the validation split. At the 5 % spoof-acceptance
operating point the model rejects 169 of 1,655 genuine speakers, against 1,025 for
the baseline. In operational terms, this is the difference between a system that is
unusable and one that is worth engineering.

### 5.3 Learning behaviour

<figure>
<img src="figures/best_candidate_epochs.png" alt="Validation EER and loss by epoch">
<div class="caption">Figure 2 — Candidate 2 over ten epochs. Left: validation EER,
with the selected epoch 9 marked. Right: training and validation cross-entropy. The
validation loss is volatile while the EER improves, which is why selection is based
on EER rather than on loss.</div>
</figure>

The EER falls quickly in the first four epochs, from 27.8 % to 9.9 %, then improves
more slowly and unevenly. The best value, 7.73 %, arrives at epoch 9; epoch 10
regresses to 10.7 %. The right-hand panel explains the shape: validation loss spikes
at epochs 3, 6, 8 and 10 while training loss falls smoothly. The model's ranking of
utterances is improving even when its calibration is collapsing, which is the
classic argument for using a threshold-free selection metric.

### 5.4 Why it wins

Three factors combine. AASIST's graph formulation matches the structure of spoofing
artifacts better than a temporal sequence model. The 160-dimensional readout gives the
linear head a compact, informative summary. And wav2vec2 features, while not designed
for spoofing, retain enough low-level detail to support the graph backend — more so,
on this data, than WavLM features do.

## 6. Evaluation Protocol

### 6.1 Metrics

**Equal error rate (EER)** is the threshold at which false accepts and false rejects
are equal. It is threshold-free and therefore the primary selection metric.
**Minimum detection cost (minDCF)** evaluates the same score distribution under an
explicit cost model: a spoof prior of 0.05, with unit cost for misses and false
alarms. **Accuracy** and **macro F1** are reported at the EER threshold. **FRR at
5 % FAR** answers a practical question: if the system is tuned to accept only 5 % of
spoofs, how many genuine speakers does it wrongly reject? Scores are the logit
difference between the bonafide and spoof classes.

### 6.2 Early stopping and selection

Training runs for a fixed maximum number of epochs, validates after every epoch, and
records a checkpoint whenever validation EER improves. Training stops after three
consecutive epochs without improvement. The best checkpoint — not the last one — is
evaluated on test. This matters here: in candidate 1 the best epoch is 7 while
training continues to 10, and in candidate 2 the best is 9 while epoch 10 regresses.

The selection rule is deliberately narrow. Validation EER is the only signal;
accuracy, F1 and loss are reported but never used to choose a checkpoint. The test
split is touched once. That discipline is what makes the numbers comparable across
architectures.

### 6.3 Multi-crop and the operating point

Utterances are padded to a fixed 4.04 seconds, which means a decision can depend on
where the artifact happens to fall. Multi-crop evaluation averages the logits of the
first, middle and last windows and re-scores the utterance. It consistently improves
EER by one to two points and is reported alongside the single-crop number.

The 5 % FAR operating point is computed from the predictions by choosing the
threshold above which 5 % of spoof scores lie, then counting genuine rejections. It
is an in-sample diagnostic rather than a validated deployment threshold, and is
labelled as such wherever it appears.

### 6.4 What the volatility means

The loss curves in Figure 2 are not a cosmetic detail. A model can rank utterances
well while being badly calibrated, and the two properties respond differently to
training. Selecting on loss would have chosen epoch 9 here by luck, but in candidate
1 it would have chosen an overfitted checkpoint. Selecting on EER is the more robust
choice for a detection system whose deployment threshold will be tuned separately.

## 7. An Innovative Frontend: Phase-Aware MFCC

### 7.1 What we built

Plain MFCC keeps magnitude and discards phase. Phase carries vocoder artifacts —
group-delay discontinuities and phase incoherence — that magnitude spectrograms hide.
We built a frontend that keeps both, plus a learnable per-band trust mechanism.

Each utterance becomes a four-channel time-frequency image: a 64-band log-mel
spectrogram with per-utterance normalisation, its first and second temporal deltas,
and a mel-band **modified group delay** channel. Group delay is the negative
frequency derivative of the STFT phase,

```
tau(w) = (Xr*Yr + Xi*Yi) / |X|^(2*gamma)
```

computed with an extra STFT under the time-weighted window `n·w[n]`, and mapped to mel
bands with the filterbank. A learnable gate, one logit per band, multiplies the phase
channel so the network can suppress bands whose phase is unreliable.

### 7.2 Plugging it into DeepFense

DeepFense's registry design made this a contained change. The frontend is a single
module registered under a new string key, plus one import line in the package
initialiser. The backend is a small squeeze-excite ResNet that consumes the
four-channel image and produces a 256-dimensional embedding. Neither the trainer, the
data pipeline, nor the command-line interface needed modification. The complete
trainable model has 2.97 million parameters and no pretraining.

### 7.3 Results

| Variant | Test EER | minDCF | Accuracy | FRR at 5 % FAR |
|---|---|---|---|---|
| Magnitude only (3 channels) | 1.32 % | 0.0738 | 0.974 | 0.18 % |
| With phase (4 channels) | **0.85 %** | **0.0427** | **0.992** | **0.00 %** |

The phase channel is a real but secondary gain: removing it costs 0.47 percentage
points. Magnitude alone already reaches 1.32 %, so the spectrogram–CNN pipeline, not
the phase feature, is doing the work.

### 7.4 Why the result looked too good

A 0.85 % EER is eight times better than the best frozen-transformer model, from a
model with thirty-two times fewer parameters and no pretraining. Two details made
that implausible rather than impressive.

First, the ablation: the interesting part of the design — phase — contributed only a
small part of the gain. Second, the size of the gap: it was far larger than any
architecture effect measured elsewhere in the study, including the entire 2 × 2
matrix. When a result is that far outside the distribution of every other
experiment, the correct response is not to tune it further but to ask what it is
measuring.

## 8. The Vocoder-Stamping Hypothesis

### 8.1 The test

If the model had learned to detect synthesis, it should still work when it meets a
synthesis system it has never seen. We therefore trained two models under a
leave-one-vocoder-out protocol: one saw natural speech and VITS and was tested on
natural speech and FastPitch; the other saw natural speech and FastPitch and was
tested on natural speech and VITS. The held-out system never appeared in training or
validation, so neither the weights nor the checkpoint selection could exploit it.

### 8.2 The evidence

<figure>
<img src="figures/vocoder_gap.png" alt="In-distribution versus held-out-vocoder EER">
<div class="caption">Figure 3 — The same architecture, the same test rows, with and
without the target vocoder in training. The in-distribution number does not survive
the transfer.</div>
</figure>

| Evaluation | Test EER | FRR at 5 % FAR |
|---|---|---|
| Both vocoders seen | 0.85 % | 0.0 % |
| Held-out FastPitch/HiFiGAN | 9.86 % | 20.5 % |
| Held-out VITS | 17.95 % | 47.6 % |

Same test rows, same architecture; the only difference is whether the target system
was present during training. The degradation is thirteen- to nineteen-fold, and the
genuine-rejection rate rises from zero to one in five, or nearly one in two.

Two further probes agree. Adding white noise at 10 dB SNR — a level at which speech
is still fully intelligible — pushes EER to 45 %. Low-pass filtering at 4 kHz, which
removes the 4–8 kHz band where vocoder anti-imaging artifacts live, pushes it to
23 %. Occluding any single 16-band block of the input costs six to fifteen times the
EER, so the cue is broadband rather than a single narrow artifact.

We also checked for data leakage. Identifiers and filenames are disjoint across
splits, the audio format is identical for both labels, duration separates the classes
only weakly, and ten global audio statistics reach at best an AUC of 0.71. There is
no train/test contamination and no metadata shortcut. What remains is a property of
the signal.

### 8.3 Mechanism

The most consistent explanation is a **vocoder stamp**: a broadband, high-SNR
spectral texture that distinguishes each synthesis system from natural speech. ODSS
contains only two systems, both from the same generation, so that texture is
perfectly correlated with the label. A convolutional network trained on clean
spectrograms has both the capacity and the incentive to learn it, and nothing in the
recipe — no augmentation, no codec simulation, no cross-system split — pushes it
towards anything else.

### 8.4 Why it was not considered our best model

The 0.85 % figure is a valid measurement of performance on the ODSS test split. It is
not a valid estimate of deepfake detection ability. Reporting it as the project's
best model would conflate "separates these two vocoders from these recordings" with
"detects synthetic speech", and the leave-one-vocoder-out result shows those are
different claims.

The model was therefore retained as an instructive result, not as the recommended
system. The project's best defensible model remains candidate 2, at 7.38 % test EER,
with the caveat that candidate 2 has not itself been run under the cross-vocoder
protocol. Closing that gap is the natural next experiment.

## 9. Conclusion

Three conclusions follow from the study.

**The backend is the lever.** With a frozen encoder, replacing Nes2Net with AASIST
cut test EER by 16.6 percentage points, while changing the encoder moved it by at
most 7.6 points and in a backend-dependent direction. The practical recipe for this
hardware budget is a frozen self-supervised frontend and a well-chosen attentive
backend.

**Near-perfect numbers are a warning.** The handcrafted branch reached 0.85 % and
looked like a breakthrough. Under a cross-vocoder test it degraded to 9.86 % and
17.95 %. The evaluation protocol, not the architecture, was the most valuable thing
the project produced.

**Dataset diversity is a property of the benchmark.** Two vocoders are not enough to
distinguish "detects spoofing" from "detects this vocoder". The next step that would
most improve this work is not a larger model but a harder evaluation: more synthesis
systems, codec and noise conditions, and a leave-one-system-out row reported by
default.

## Appendix — Reproducibility

All experiments are defined by YAML configurations under `experiments/`, run through a
common preflight/train/evaluate/test wrapper. Each run directory contains the best
checkpoint, the full training log, per-epoch metrics, plots, and per-utterance
predictions with the 5 % FAR operating point. The dataset splits, class weights,
early-stopping rule and metric definitions are identical across models.

The four compared models, the 15-epoch continuation, the handcrafted branch and the
two leave-one-vocoder-out runs are all preserved on disk, with companion progress
logs for each. Results in this report were read from those artifacts rather than
transcribed, and the figures were generated from the same per-epoch metric files.
