# Best checkpoints

One `best_model.pth` per experiment, renamed descriptively. Each is the checkpoint with the
lowest **validation EER** from its run (not the last epoch). All were trained on ODSS with
seed 42 and the same splits.

Load with:

```python
import torch
state = torch.load("cand2_w2v2-aasist_e9.pth", map_location="cpu", weights_only=False)
model.load_state_dict(state["model_state"])
# keys: model_state, optimizer_state, epoch, step, best_metric, score_version
```

| File | Experiment | Architecture | Best epoch | Val EER | Test EER | minDCF | FRR @5% FAR |
|---|---|---|---|---|---|---|---|
| `baseline_w2v2-nes2net_e10.pth` | Baseline | wav2vec2-base (frozen) + Nes2Net | 10 | 0.2459 | 0.2399 | 0.8977 | 61.9% |
| `cand1_wavlm-aasist_e7.pth` | Candidate 1 | WavLM-base (frozen) + AASIST | 7 | 0.0942 | 0.0961 | 0.5044 | 15.3% |
| `cand2_w2v2-aasist_e9.pth` | Candidate 2 (best SSL) | wav2vec2-base (frozen) + AASIST | 9 | 0.0773 | 0.0738 | 0.4041 | 10.2% |
| `cand3_wavlm-nes2net_e10.pth` | Candidate 3 | WavLM-base (frozen) + Nes2Net | 10 | 0.1662 | 0.1638 | 0.6780 | 32.9% |
| `cand3b_wavlm-nes2net_e15.pth` | Candidate 3b | WavLM-base (frozen) + Nes2Net | 15 | 0.1505 | 0.1498 | 0.6824 | 29.8% |
| `cand6a_phasemfcc-mag_seresnet_e5.pth` | Exploratory 6a | phase_mfcc magnitude-only (3 ch) + SE-ResNet | 5 | 0.0144 | 0.0132 | 0.0738 | 0.18% |
| `cand6b_phasemfcc-phase_seresnet_e9.pth` | Exploratory 6b | phase_mfcc with phase (4 ch) + SE-ResNet | 9 | 0.0097 | 0.0085 | 0.0427 | 0.0% |
| `loso_fastpitch_e4.pth` | LOSO: FastPitch held out | phase_mfcc with phase + SE-ResNet | 4 | 0.0278 | 0.0986 | 0.4860 | 20.5% |
| `loso_vits_e4.pth` | LOSO: VITS held out | phase_mfcc with phase + SE-ResNet | 4 | 0.0035 | 0.1795 | 0.7517 | 47.6% |

## Notes

- **`cand2_w2v2-aasist_e9.pth` is the recommended model.** 7.38 % test EER, 0.4041 minDCF,
  10.2 % FRR at 5 % FAR. It has not been tested under the cross-vocoder protocol.
- **`cand6b_phasemfcc-phase_seresnet_e9.pth` is not generalisable.** Its 0.85 % is a
  within-ODSS, both-vocoders-seen result; the same architecture scores 9.86 % and 17.95 %
  when one vocoder is held out (see `loso_*.pth`). Do not quote 0.85 % as detection ability.
- **The LOSO checkpoints are trained on one vocoder only.** Their validation EER is on the
  seen systems; their test EER is on the held-out system. Read them as a pair.
- Sizes differ because the frozen SSL encoder is stored inside the checkpoint
  (~380 MB). The handcrafted models are ~36 MB.
- Full metadata, hashes and original run paths are in `checkpoints.csv` and `SHA256SUMS.txt`.
