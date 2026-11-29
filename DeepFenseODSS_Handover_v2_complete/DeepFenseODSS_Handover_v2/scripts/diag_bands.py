#!/usr/bin/env python
"""Per-band discriminability analysis for the phase_mfcc + SE-ResNet detector.

For every test utterance, computes per-mel-band statistics of the frontend's
log-mel channel and phase channel, then reports:
  - mean spectrum by label (in CMVN units)
  - single-band AUC for each band (mean and temporal std)
  - duration AUC from the audio headers

This shows whether the decision is concentrated in a few bands (artifact) or
spread across the spectrum (broadband cue).
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from omegaconf import OmegaConf
from sklearn.metrics import roc_auc_score

from deepfense.models import *  # noqa
from deepfense.utils.registry import build_detector

ROOT = Path(os.environ.get("ODSS_ROOT", "/home/arch/Documents/DeepFenseODSS"))
META = Path(os.environ.get("ODSS_METADATA", ROOT / "metadata-20261125T142350Z-1-001" / "metadata"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)
    model = build_detector(cfg.model.type, OmegaConf.to_container(cfg.model, resolve=True))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state"])
    fe = model.frontend.eval()
    sr = int(cfg.data.sampling_rate)
    max_len = int(cfg.data[args.split].base_transform[0].max_len)

    df = pd.read_parquet(META / f"odss_{args.split}.parquet")
    if args.limit:
        df = df.iloc[: args.limit]
    y = (df.label.values == "bonafide").astype(int)

    means, stds, phase_means, durs = [], [], [], []
    with torch.inference_mode():
        for i, (p, ) in enumerate(zip(df.path)):
            fp = ROOT / "odss" / p
            info = sf.info(str(fp))
            durs.append(info.frames / info.samplerate)
            x, _ = sf.read(str(fp), dtype="float32")
            if x.ndim > 1:
                x = x.mean(1)
            if len(x) > max_len:
                x = x[len(x) // 2 - max_len // 2: len(x) // 2 + max_len // 2]
            if len(x) < max_len:
                reps = int(np.ceil(max_len / len(x)))
                x = np.tile(x, reps)[:max_len]
            t = torch.from_numpy(np.ascontiguousarray(x))[None]
            f = fe(t)  # [1, C, 64, T]
            logmel = f[0, 0]
            means.append(logmel.mean(dim=1).numpy())
            stds.append(logmel.std(dim=1).numpy())
            if f.shape[1] > 3:
                phase_means.append(f[0, 3].abs().mean(dim=1).numpy())
            if (i + 1) % 500 == 0:
                print("processed", i + 1, flush=True)

    means = np.stack(means)
    stds = np.stack(stds)
    durs = np.array(durs)
    out = {"n": len(y), "duration_auc": float(roc_auc_score(y, durs))}
    print("duration AUC:", round(out["duration_auc"], 4))

    band_auc_mean = [float(roc_auc_score(y, means[:, b])) for b in range(means.shape[1])]
    band_auc_std = [float(roc_auc_score(y, stds[:, b])) for b in range(stds.shape[1])]
    out["band_auc_mean"] = band_auc_mean
    out["band_auc_std"] = band_auc_std
    print("\nper-band AUC (mean over time) vs bonafide:")
    for b in range(means.shape[1]):
        print(f"  band {b:2d}: mean AUC {band_auc_mean[b]:.3f}  std AUC {band_auc_std[b]:.3f}")
    if phase_means:
        phase_means = np.stack(phase_means)
        band_auc_phase = [float(roc_auc_score(y, phase_means[:, b])) for b in range(phase_means.shape[1])]
        out["band_auc_phase"] = band_auc_phase
        print("\nphase |.| per-band AUC:")
        print("  " + " ".join(f"{a:.2f}" for a in band_auc_phase))
    print("\nmean log-mel spectrum by label (first 16 bands):")
    print("  bona:", np.round(means[y == 1].mean(0)[:16], 3).tolist())
    print("  spoof:", np.round(means[y == 0].mean(0)[:16], 3).tolist())
    print("  diff:", np.round(means[y == 0].mean(0)[:16] - means[y == 1].mean(0)[:16], 3).tolist())
    print("mean log-mel spectrum by label (last 16 bands):")
    print("  bona:", np.round(means[y == 1].mean(0)[-16:], 3).tolist())
    print("  spoof:", np.round(means[y == 0].mean(0)[-16:], 3).tolist())
    print("  diff:", np.round(means[y == 0].mean(0)[-16:] - means[y == 1].mean(0)[-16:], 3).tolist())
    if args.out:
        Path(args.out).write_text(pd.Series(out).to_json(indent=2))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
