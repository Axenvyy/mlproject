# Frontend Components

Frontends are responsible for converting raw audio waveforms into high-level features or representations.

## Available Frontends

### 1. Wav2Vec2 (`wav2vec2`)
Supports both Fairseq (original) and HuggingFace implementations.

**Configuration Signature:**
```yaml
frontend:
  type: wav2vec2
  args:
    source: string
    ckpt_path: string
    freeze: bool
```

**Parameters:**

* **source** - (*str*) `"fairseq"` (default) or `"huggingface"`.
* **ckpt_path** - (*str*) **Fairseq**: Path to `.pt` file. **HuggingFace**: ID (e.g., `facebook/wav2vec2-base`) or path.
* **freeze** - (*bool*) Whether to freeze weights.

**Example:**
```yaml
frontend:
  type: wav2vec2
  args:
    source: huggingface
    ckpt_path: facebook/wav2vec2-base
    freeze: True
```

---

### 2. WavLM (`wavlm`)
Supports both Microsoft (original) and HuggingFace implementations.

**Configuration Signature:**
```yaml
frontend:
  type: wavlm
  args:
    source: string
    ckpt_path: string
    freeze: bool
```

**Parameters:**

* **source** - (*str*) `"unil"` (default) or `"huggingface"`.
* **ckpt_path** - (*str*) **Microsoft**: Path to `.pt` file. **HuggingFace**: ID (e.g., `microsoft/wavlm-base`) or path.
* **freeze** - (*bool*) Whether to freeze weights.

**Example:**
```yaml
frontend:
  type: wavlm
  args:
    source: huggingface
    ckpt_path: microsoft/wavlm-base
    freeze: True
```

---

### 3. HuBERT (`hubert`)
Supports both Fairseq (original) and HuggingFace implementations.

**Configuration Signature:**
```yaml
frontend:
  type: hubert
  args:
    source: string
    ckpt_path: string
    freeze: bool
```

**Parameters:**

* **source** - (*str*) `"fairseq"` (default) or `"huggingface"`.
* **ckpt_path** - (*str*) **Fairseq**: Path to `.pt` file. **HuggingFace**: Model ID.
* **freeze** - (*bool*) Whether to freeze weights.

**Example:**
```yaml
frontend:
  type: hubert
  args:
    source: fairseq
    ckpt_path: /path/to/hubert_large_ll60k.pt
    freeze: True
```

---

### 4. MERT (`mert`)
Music Audio Pre-training model, specialized for music but useful for general audio.

**Configuration Signature:**
```yaml
frontend:
  type: mert
  args:
    ckpt_path: string
    trust_remote_code: bool
    freeze: bool
```

**Parameters:**

* **source** - (*str*) `"huggingface"` (default).
* **ckpt_path** - (*str*) HF ID (e.g., `m-a-p/MERT-v1-95M`) or path.
* **trust_remote_code** - (*bool*) Needed for some MERT versions (default `True`).
* **freeze** - (*bool*) Whether to freeze weights.

**Example:**
```yaml
frontend:
  type: mert
  args:
    ckpt_path: m-a-p/MERT-v1-95M
    freeze: True
```

---

### 5. EAT (`eat`)
Efficient Audio Transformer. It performs internal Fbank extraction.

**Configuration Signature:**
```yaml
frontend:
  type: eat
  args:
    ckpt_path: string
    trust_remote_code: bool
    freeze: bool
```

**Parameters:**

* **source** - (*str*) `"huggingface"` (default).
* **ckpt_path** - (*str*) HF ID (e.g. `worstchan/EAT-large_epoch20_pretrain`).
* **trust_remote_code** - (*bool*) (default `True`).
* **freeze** - (*bool*) Whether to freeze weights.

**Example:**
```yaml
frontend:
  type: eat
  args:
    ckpt_path: worstchan/EAT-large_epoch20_pretrain
    freeze: True
```

---

### 6. LAION CLAP (`clap`)

CLAP provides a pretrained audio representation aligned with language. DeepFense
uses the LAION checkpoint through the existing Hugging Face Transformers
dependency, so no additional Python package is required. The model weights and
feature-extractor configuration are downloaded on first use.

The wrapper resamples mono waveform batches to the checkpoint's 48 kHz rate,
uses the CLAP feature extractor, and returns one pooled 512-dimensional vector
per clip as shape `(Batch, 1, 512)`. It currently requires a frozen encoder
because feature extraction includes non-differentiable preprocessing. Pair it
with a pooling/MLP backend rather than a temporal backend such as Nes2Net.

```yaml
frontend:
  type: clap
  args:
    ckpt_path: laion/clap-htsat-unfused
    input_sample_rate: 16000
    freeze: true

backend:
  type: MLP
  args:
    input_dim: 512
    projection: [256]
    norm_type: layer
    pool: mean
```

The associated ODSS experiment is
[`odss_local_clap.yaml`](../../deepfense/config/experiments/odss_local_clap.yaml).
Run the focused frontend tests with:

```powershell
python -m unittest discover -s tests -p "test_clap_frontend.py" -v
```

See the [Transformers CLAP documentation](https://huggingface.co/docs/transformers/model_doc/clap),
the [LAION CLAP checkpoint](https://huggingface.co/laion/clap-htsat-unfused),
and the [LAION CLAP repository](https://github.com/LAION-AI/CLAP) for model
details.

---

### MFCC (`mfcc`)

The MFCC frontend computes a Mel spectrogram, takes its natural logarithm,
and applies a discrete cosine transform using the existing `torchaudio`
dependency. It has no pretrained weights or model download. Input is mono
audio `(Batch, Samples)`; output is `(Batch, Frames, n_mfcc)`. Inputs should
already be padded to a common length; the optional mask is not applied.

```yaml
frontend:
  type: mfcc
  args:
    sample_rate: 16000
    n_mfcc: 64
    n_fft: 512
    hop_length: 160
    n_mels: 80
backend:
  type: Nes2Net
  args:
    input_dim: 64
    pool: mean
```

These are also the defaults. `sample_rate` must match the loaded waveform's
rate; the frontend does not resample. `n_mfcc` must not exceed `n_mels`, and
the backend input dimension must match `n_mfcc`. For Nes2Net, its scale and
channel requirements also apply. With mean pooling, the example produces a
64-dimensional embedding, so the loss `embedding_dim` must be 64.

The local three-epoch example
[`odss_local_mfcc_smoke.yaml`](../../deepfense/config/experiments/odss_local_mfcc_smoke.yaml)
uses the prepared ODSS dataset and caps each split at 100 clips per class:

```powershell
.\.venv\Scripts\python.exe train.py --config .\deepfense\config\experiments\odss_local_mfcc_smoke.yaml
```

This is a smoke test, not a reliable full-dataset performance comparison.

---

### 7. Mel Spectrogram (`mel_spec`)
Standard Mel-spectrogram extraction using `torchaudio`.

**Configuration Signature:**
```yaml
frontend:
  type: mel_spec
  args:
    n_fft: int
    hop_length: int
    n_mels: int
```

**Parameters:**

* **n_fft** - (*int*) FFT window size (default: 1024).
* **hop_length** - (*int*) Hop length (default: 160).
* **n_mels** - (*int*) Number of mel bands (default: 80).

**Example:**
```yaml
frontend:
  type: mel_spec
  args:
    n_fft: 1024
    hop_length: 160
    n_mels: 80
```

## Input/Output
*   **Input**: Raw waveform Tensor of shape `(Batch, Time)`.
*   **Output**: Feature Tensor. Shape depends on the frontend:
    *   Transformers (Wav2Vec2, WavLM, etc.): `(Batch, Time, Dim)`
    *   MFCC: `(Batch, Frames, n_mfcc)`
    *   Spectrograms (MelSpec): `(Batch, Channels, Freq, Time)` - *Note: Backends need adjustment to handle 4D input.*

---

> **Next Step**: [Backends →](backends.md)
