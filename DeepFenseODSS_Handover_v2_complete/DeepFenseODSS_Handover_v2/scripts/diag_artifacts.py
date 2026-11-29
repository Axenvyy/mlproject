#!/usr/bin/env python
"""Artifact / shortcut diagnostics for a trained ODSS detector.

Modes:
  --conditions clean,lp8k,lp4k,noise10,noise0,gain_m20
      perturb the *waveform* before the frontend (destroys fine acoustic cues)

  --occlusions band0_16,band16_32,band32_48,band48_64,ch_phase,ch_delta,ch_logmel,all_bands
      replace parts of the *frontend output* with their temporal mean (localises the cue)

Everything is scored exactly like test.py: score = logit[bonafide] - logit[spoof].
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torchaudio
from omegaconf import OmegaConf

from deepfense.models import *  # noqa: F401,F403  (registers modules)
from deepfense.data.data_utils import build_dataloader
from deepfense.training.evaluations.evaluator import Evaluator
from deepfense.utils.registry import build_detector

SR = 16000


def add_noise(x, snr_db):
    power = x.pow(2).mean(dim=1, keepdim=True).clamp_min(1e-12)
    noise_power = power / (10.0 ** (snr_db / 10.0))
    noise = torch.randn_like(x) * noise_power.sqrt()
    return x + noise


def perturb(x, kind):
    if kind == "clean":
        return x
    if kind.startswith("lp"):
        target = int(kind[2:].rstrip("k")) * 1000
        y = torchaudio.functional.resample(x, SR, target)
        return torchaudio.functional.resample(y, target, SR)
    if kind.startswith("noise"):
        return add_noise(x, float(kind[5:]))
    if kind == "gain_m20":
        return x * 0.1
    if kind == "gain_p20":
        return x * 10.0
    raise ValueError(kind)


def band_occlude(feats, lo, hi):
    out = feats.clone()
    out[:, :, lo:hi, :] = out[:, :, lo:hi, :].mean(dim=-1, keepdim=True)
    return out


def channel_occlude(feats, lo, hi):
    out = feats.clone()
    out[:, lo:hi, :, :] = 0.0
    return out


def occlude(feats, kind):
    if kind == "all_bands":
        out = feats.clone()
        out = out.mean(dim=-1, keepdim=True).expand_as(out)
        return out
    for lo, hi in ((0, 16), (16, 32), (32, 48), (48, 64)):
        if kind == f"band{lo}_{hi}":
            return band_occlude(feats, lo, hi)
    channels = {"ch_logmel": (0, 1), "ch_delta": (1, 3), "ch_phase": (3, 4)}
    if kind in channels:
        return channel_occlude(feats, *channels[kind])
    raise ValueError(kind)


def stats(y, s):
    y = np.asarray(y).astype(bool)
    s = np.asarray(s)
    spoof, genuine = s[~y], s[y]
    threshold = np.sort(spoof)[::-1][int(len(spoof) * 0.05)]
    return {
        "eer": float(0.0),
        "frr_at_5far": float((genuine <= threshold).mean()),
        "spoof_accepted_at_5far": float((spoof > threshold).mean()),
        "score_mean_bona": float(genuine.mean()),
        "score_mean_spoof": float(spoof.mean()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--conditions", default="clean")
    p.add_argument("--occlusions", default="")
    p.add_argument("--out", default="")
    args = p.parse_args()

    cfg = OmegaConf.load(args.config)
    device = "cuda"
    model = build_detector(cfg.model.type, OmegaConf.to_container(cfg.model, resolve=True)).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"])
    model.eval()

    data = OmegaConf.to_container(cfg.data[args.split], resolve=True)
    data["label_map"] = OmegaConf.to_container(cfg.data.label_map, resolve=True)
    data["sampling_rate"] = cfg.data.sampling_rate
    loader = build_dataloader(data)

    metrics_cfg = {
        "ACC": {}, "F1_SCORE": {}, "EER": {},
        "minDCF": {"Pspoof": 0.05, "Cmiss": 1, "Cfa": 1},
        "loss": "CrossEntropy",
    }
    evaluator = Evaluator(metrics_cfg)

    conditions = [c for c in args.conditions.split(",") if c]
    occlusions = [o for o in args.occlusions.split(",") if o]
    results = {}

    for kind in conditions:
        labels_all, scores_all = [], []
        with torch.inference_mode():
            for batch in loader:
                x = batch["x"].to(device)
                y = batch["label"].to(device)
                x = perturb(x, kind)
                out = model(x)
                labels_all.append(y.cpu().numpy())
                scores_all.append(out["scores"].cpu().numpy())
        labels = np.concatenate(labels_all)
        scores = np.concatenate(scores_all)
        m = evaluator.evaluate(labels, scores)
        row = {"perturb": kind, "EER": float(m.get("EER", float("nan"))),
               "ACC": float(m.get("ACC", float("nan"))),
               "minDCF": float(m.get("minDCF", float("nan")))}
        row.update(stats(labels, scores))
        row["eer"] = row.pop("EER")
        results[kind] = row
        print(json.dumps({"condition": kind, **row}), flush=True)

    for kind in occlusions:
        labels_all, scores_all = [], []
        with torch.inference_mode():
            for batch in loader:
                x = batch["x"].to(device)
                y = batch["label"].to(device)
                feats = model.frontend(x)
                if feats.ndim != 4:
                    raise SystemExit("occlusion requires 4-D [B,C,F,T] frontend features")
                feats = occlude(feats, kind)
                emb = model.backend(feats)
                logits = model.losses[0].get_logits(emb)
                scores = logits[:, 1] - logits[:, 0]
                labels_all.append(y.cpu().numpy())
                scores_all.append(scores.cpu().numpy())
        labels = np.concatenate(labels_all)
        scores = np.concatenate(scores_all)
        m = evaluator.evaluate(labels, scores)
        row = {"occlusion": kind, "EER": float(m.get("EER", float("nan"))),
               "ACC": float(m.get("ACC", float("nan"))),
               "minDCF": float(m.get("minDCF", float("nan")))}
        row.update(stats(labels, scores))
        row["eer"] = row.pop("EER")
        results[f"occ:{kind}"] = row
        print(json.dumps({"occlusion": kind, **row}), flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
