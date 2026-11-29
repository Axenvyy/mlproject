#!/usr/bin/env python
"""Generic runner for DeepFense ODSS experiments.

Modes:
  preflight --config X   build model, forward/backward one train + one val batch
  train     --config X   run train.py, record the run directory
  eval      --run DIR    val single-crop + multi-crop + integrity checks
  test      --run DIR    held-out test + 5% operating point
  test      --run DIR --checkpoint FILE
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

BASE = Path(os.environ.get("DEEPFENSE_HOME", Path.home() / "deepfense-local"))
ROOT = Path(os.environ.get("ODSS_ROOT", Path.home() / "Documents" / "DeepFenseODSS"))
PROJECT_DIR = Path(os.environ.get("DEEPFENSE_PROJECT", BASE / "deepfense-project"))
PARQUET_DIR = Path(
    os.environ.get("ODSS_METADATA", ROOT / "metadata-20261125T142350Z-1-001" / "metadata")
)
RUNS_DIR = BASE / "runs"


def run_dir_for(cfg_path):
    cfg = OmegaConf.load(cfg_path)
    marker = RUNS_DIR / f"{Path(cfg_path).stem}.txt"
    if marker.is_file():
        return Path(marker.read_text().strip())
    candidates = sorted(
        (d for d in Path(cfg.output_dir).glob(f"{cfg.exp_name}*") if d.is_dir()),
        key=lambda d: d.stat().st_mtime,
    )
    if not candidates:
        raise FileNotFoundError(f"no run directory for {cfg.exp_name}")
    return candidates[-1]


def preflight(cfg_path):
    import deepfense.models  # noqa: F401
    from deepfense.data.data_utils import build_dataloader
    from deepfense.utils.registry import build_detector

    cfg = OmegaConf.load(cfg_path)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    print("GPU:", torch.cuda.get_device_name(0), torch.__version__, flush=True)

    model = build_detector(
        cfg.model.type, OmegaConf.to_container(cfg.model, resolve=True)
    ).to("cuda")
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"params: total={total:,} trainable={trainable:,}", flush=True)

    for split in ("train", "val"):
        data = OmegaConf.to_container(cfg.data[split], resolve=True)
        data["label_map"] = OmegaConf.to_container(cfg.data.label_map, resolve=True)
        data["sampling_rate"] = cfg.data.sampling_rate
        data["num_workers"] = 0
        batch = next(iter(build_dataloader(data)))
        x, mask, labels = batch["x"].cuda(), batch["mask"].cuda(), batch["label"].cuda()
        model.train(split == "train")
        with torch.set_grad_enabled(split == "train"):
            outputs = model(x, mask=mask)
            loss = model.compute_loss(outputs, labels)
            if not torch.isfinite(loss) or not torch.isfinite(outputs["logits"]).all():
                raise ValueError(f"{split}: non-finite loss or logits")
            if split == "train":
                loss.backward()
        print(
            split, "batch:", tuple(x.shape),
            "emb:", tuple(outputs["embeddings"].shape),
            "loss:", float(loss.detach()), flush=True,
        )
        del batch, x, mask, labels, outputs, loss
    del model
    torch.cuda.empty_cache()
    print("Preflight passed; no weights updated.", flush=True)


def train(cfg_path, resume=None):
    cfg = OmegaConf.load(cfg_path)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    command = [sys.executable, "train.py", "--config", str(cfg_path)]
    if resume:
        command += ["--resume", str(resume)]
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_DIR, check=True, env=env)
    run = run_dir_for(cfg_path)
    RUNS_DIR.mkdir(exist_ok=True)
    (RUNS_DIR / f"{Path(cfg_path).stem}.txt").write_text(str(run))
    print("Run directory:", run, flush=True)


def _labels(split, parquet=None):
    path = Path(parquet) if parquet else PARQUET_DIR / f"odss_{split}.parquet"
    table = pd.read_parquet(path)
    return table, table.label.map({"spoof": 0, "bonafide": 1}).to_numpy()


def _split_parquet(run, split):
    """Use the run's own config so subset experiments (e.g. LOSO) validate correctly."""
    for name in ("config_local.yaml", "config.yaml"):
        cfg_path = Path(run) / name
        if cfg_path.is_file():
            cfg = OmegaConf.load(cfg_path)
            files = cfg.data.get(split, {}).get("parquet_files")
            if files:
                return Path(files[0])
    return None


def _check(run, split, output, results, checkpoint):
    expected, labels = _labels(split, _split_parquet(run, split))
    predictions = pd.read_csv(output / "results/predictions/ODSS_predictions.txt")
    if (
        len(predictions) != len(expected)
        or not predictions.ID_audio.astype(str)
        .reset_index(drop=True)
        .equals(expected.ID.astype(str).reset_index(drop=True))
        or not (predictions.label.to_numpy() == labels).all()
    ):
        raise ValueError("Prediction rows do not match metadata.")
    scores = (predictions.score_class1 - predictions.score_class0).to_numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores.")
    spoof, genuine = scores[labels == 0], scores[labels == 1]
    threshold = np.sort(spoof)[::-1][int(len(spoof) * 0.05)]
    op = {
        "diagnostic": "in-sample; not independently validated",
        "split": split,
        "checkpoint": str(checkpoint),
        "rule": "score > threshold",
        "threshold": float(threshold),
        "spoof_accepted": int((spoof > threshold).sum()),
        "spoof_total": len(spoof),
        "genuine_rejected": int((genuine <= threshold).sum()),
        "genuine_total": len(genuine),
    }
    (output / "operating_point_5pct.json").write_text(json.dumps(op, indent=2))
    print(json.dumps({"results": results, "operating_point_5pct": op}, indent=2), flush=True)


def evaluate(run, split, multicrop=False, checkpoint=None):
    run = Path(run)
    if checkpoint is None:
        checkpoint = run / "best_model.pth"
        if not checkpoint.is_file():
            checkpoint = run / "ckpts/latest.pth"
    else:
        checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    config = run / "config_local.yaml"
    if not config.is_file():
        config = run / "config.yaml"

    name = "multicrop" if multicrop else "singlecrop"
    output = run / f"{split}_{name}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    command = [
        sys.executable, "test.py", "--config", str(config),
        "--checkpoint", str(checkpoint), "--split", split,
        "--output-dir", str(output),
    ]
    if multicrop:
        command.append("--multi-crop")
    subprocess.run(
        command, cwd=PROJECT_DIR, check=True,
        env=dict(os.environ, PYTHONUNBUFFERED="1"),
    )
    results = json.loads((output / "results.json").read_text())
    print(name, json.dumps(results), flush=True)
    _check(run, split, output, results, checkpoint)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("preflight", "train", "eval", "test"))
    parser.add_argument("--config")
    parser.add_argument("--run")
    parser.add_argument("--checkpoint")
    parser.add_argument("--resume", help="checkpoint to resume training from")
    parser.add_argument("--multi-crop", action="store_true")
    args = parser.parse_args()

    if args.mode == "preflight":
        preflight(args.config)
    elif args.mode == "train":
        train(args.config, resume=args.resume)
    elif args.mode == "eval":
        if args.multi_crop:
            evaluate(args.run, "val", multicrop=True, checkpoint=args.checkpoint)
        else:
            evaluate(args.run, "val", multicrop=False, checkpoint=args.checkpoint)
            evaluate(args.run, "val", multicrop=True, checkpoint=args.checkpoint)
    else:
        evaluate(args.run, "test", checkpoint=args.checkpoint)


if __name__ == "__main__":
    main()
