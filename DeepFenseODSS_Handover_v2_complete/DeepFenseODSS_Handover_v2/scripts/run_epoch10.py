#!/usr/bin/env python
"""Run the odss_colab.ipynb epoch-10 control experiment locally.

Mirrors the notebook cells: metadata verification, portable config, GPU
preflight, epoch-10 training resumed from the epoch-9 best checkpoint, then
val evaluation (single-crop + multi-crop) and the 5% operating-point report.

Usage: python run_epoch10.py [verify|preflight|train|eval|all]
"""
import hashlib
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

BASE = Path.home() / "deepfense-local"
DRIVE_ROOT = Path.home() / "Documents" / "DeepFenseODSS"

SOURCE_ZIP = DRIVE_ROOT / "source_snapshot.zip"
PARQUET_DIR = DRIVE_ROOT / "metadata-20261125T142350Z-1-001" / "metadata"
EPOCH9_CHECKPOINT = (
    DRIVE_ROOT
    / "ODSS_Epoch9_Control_BS10_LR3e5_20261125_073819"
    / "best_model.pth"
)
PROJECT_DIR = BASE / "deepfense-project"
AUDIO_ROOT = DRIVE_ROOT / "odss"
OUTPUT_ROOT = DRIVE_ROOT / "outputs"
LOG_DIR = BASE / "logs"

EXPERIMENT = "epoch10_control"
EXP_NAME = "ODSS_Colab_Epoch10_Control"
RESUME_CHECKPOINT = None  # set to a run's ckpts/latest.pth to resume an interrupted run


def verify_and_config():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split in ("train", "val", "test"):
        table = pd.read_parquet(PARQUET_DIR / f"odss_{split}.parquet")
        if table.empty or not {"ID", "path", "label"}.issubset(table.columns):
            raise ValueError(f"{split}: missing data or required columns")
        if table[["ID", "path", "label"]].isna().any().any() or set(table.label) != {
            "bonafide",
            "spoof",
        }:
            raise ValueError(f"{split}: invalid IDs, paths or labels")
        for path in table.path:
            relative = Path(path)
            if (
                relative.is_absolute()
                or "\\" in path
                or ".." in relative.parts
                or not (AUDIO_ROOT / relative).is_file()
            ):
                raise ValueError(f"{split}: invalid or missing audio path: {path}")
        splits[split] = table
        print(split, len(table), table.label.value_counts().to_dict(), flush=True)
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(splits[left].ID) & set(splits[right].ID):
            raise ValueError(f"Source IDs overlap between {left} and {right}")

    cfg = OmegaConf.load(
        PROJECT_DIR / "deepfense/config/experiments/odss_epoch9_control.yaml"
    )
    cfg.exp_name = EXP_NAME
    cfg.output_dir = str(OUTPUT_ROOT)
    cfg.training.epochs = 10
    for split in ("train", "val", "test"):
        section = cfg.data[split]
        section.parquet_files = [str(PARQUET_DIR / f"odss_{split}.parquet")]
        section.root_dir = str(AUDIO_ROOT)
        section.target_sr = 16000
    if cfg.data.train.get("augment_transform"):
        raise ValueError("These control experiments must not use augmentation.")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    config_path = (
        OUTPUT_ROOT
        / f"{cfg.exp_name}_config_{datetime.now():%Y%m%d_%H%M%S_%f}.yaml"
    )
    OmegaConf.save(cfg, config_path)
    (BASE / "active_config.txt").write_text(str(config_path))
    print("Saved config:", config_path, flush=True)
    return config_path


def preflight(cfg, config_path, checkpoint):
    import deepfense.models  # noqa: F401
    from deepfense.data.data_utils import build_dataloader
    from deepfense.utils.registry import build_detector

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    print("GPU:", torch.cuda.get_device_name(0), torch.__version__, flush=True)

    model = build_detector(
        cfg.model.type, OmegaConf.to_container(cfg.model, resolve=True)
    ).to("cuda")
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("score_version") != "cross_entropy_logit_difference_v1" or not (
            1 <= state.get("epoch", 0) <= 10
        ):
            raise ValueError("Resume checkpoint has an incompatible score version or epoch.")
        if state["epoch"] == 10 and state.get("batch_idx") is None:
            raise ValueError("Checkpoint already completed epoch 10.")
        model.load_state_dict(state["model_state"], strict=True)
        print("Resuming epoch:", state["epoch"], "batch:", state.get("batch_idx"), flush=True)
        del state

    for split in ("train", "val"):
        data = OmegaConf.to_container(cfg.data[split], resolve=True)
        data["label_map"] = OmegaConf.to_container(cfg.data.label_map, resolve=True)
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
        print(split, "batch:", tuple(x.shape), "loss:", float(loss.detach()), flush=True)
        model.zero_grad(set_to_none=True)
        del batch, x, mask, labels, outputs, loss
    del model
    torch.cuda.empty_cache()

    signature = (
        EXPERIMENT,
        str(checkpoint),
        hashlib.sha256(config_path.read_bytes()).hexdigest(),
    )
    (BASE / "preflight_signature.json").write_text(json.dumps(list(signature)))
    print("Preflight passed; no model weights were updated.", flush=True)


def newest_run(prefix=EXP_NAME):
    candidates = sorted(
        (d for d in OUTPUT_ROOT.glob(f"{prefix}*") if d.is_dir()),
        key=lambda d: d.stat().st_mtime,
    )
    if not candidates:
        raise FileNotFoundError(f"no run directory under {OUTPUT_ROOT} for {prefix}")
    return candidates[-1]


def train(config_path, checkpoint):
    signature = (
        EXPERIMENT,
        str(checkpoint),
        hashlib.sha256(config_path.read_bytes()).hexdigest(),
    )
    stored = json.loads((BASE / "preflight_signature.json").read_text())
    if list(signature) != stored:
        raise ValueError("Experiment, checkpoint or config changed after preflight.")

    command = [sys.executable, "train.py", "--config", str(config_path)]
    if checkpoint is not None:
        command += ["--resume", str(checkpoint)]
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_DIR, check=True, env=env)
    run = newest_run()
    print("Run directory:", run, flush=True)
    return run


def evaluate(run):
    json_path = BASE / "eval_run.txt"
    checkpoint = run / "best_model.pth"
    if not checkpoint.is_file():
        checkpoint = run / "ckpts" / "latest.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"no checkpoint in {run}")
    print("Evaluating checkpoint:", checkpoint, flush=True)
    json_path.write_text(str(run))

    expected = pd.read_parquet(PARQUET_DIR / "odss_val.parquet")
    labels = expected.label.map({"spoof": 0, "bonafide": 1}).to_numpy()

    for multicrop in (False, True):
        name = "multicrop" if multicrop else "singlecrop"
        output = run / f"validation_{name}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        command = [
            sys.executable,
            "test.py",
            "--config",
            str(run / "config.yaml"),
            "--checkpoint",
            str(checkpoint),
            "--split",
            "val",
            "--output-dir",
            str(output),
        ]
        if multicrop:
            command.append("--multi-crop")
        subprocess.run(
            command, cwd=PROJECT_DIR, check=True, env=dict(os.environ, PYTHONUNBUFFERED="1")
        )
        results = json.loads((output / "results.json").read_text())
        print(name, json.dumps(results), flush=True)

        prediction_path = output / "results/predictions/ODSS_predictions.txt"
        predictions = pd.read_csv(prediction_path)
        if (
            len(predictions) != len(expected)
            or not predictions.ID_audio.astype(str)
            .reset_index(drop=True)
            .equals(expected.ID.astype(str).reset_index(drop=True))
            or not (predictions.label.to_numpy() == labels).all()
        ):
            raise ValueError("Prediction rows do not match validation metadata.")
        scores = (predictions.score_class1 - predictions.score_class0).to_numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite validation scores.")
        spoof, genuine = scores[labels == 0], scores[labels == 1]
        threshold = np.sort(spoof)[::-1][int(len(spoof) * 0.05)]
        operating_point = {
            "diagnostic": "in-sample; not independently validated",
            "rule": "score > threshold",
            "threshold": float(threshold),
            "spoof_accepted": int((spoof > threshold).sum()),
            "spoof_total": len(spoof),
            "genuine_rejected": int((genuine <= threshold).sum()),
            "genuine_total": len(genuine),
        }
        (output / "operating_point_5pct.json").write_text(
            json.dumps(operating_point, indent=2), encoding="utf-8"
        )
        print("In-sample diagnostic:", operating_point, flush=True)
        print("Predictions:", prediction_path, flush=True)
    return run


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "verify":
        verify_and_config()
        return
    if mode == "preflight":
        cfg = OmegaConf.load(Path((BASE / "active_config.txt").read_text()))
        checkpoint = (
            Path(RESUME_CHECKPOINT) if RESUME_CHECKPOINT else EPOCH9_CHECKPOINT
        )
        preflight(cfg, Path((BASE / "active_config.txt").read_text()), checkpoint)
        return
    if mode == "train":
        config_path = Path((BASE / "active_config.txt").read_text())
        checkpoint = (
            Path(RESUME_CHECKPOINT) if RESUME_CHECKPOINT else EPOCH9_CHECKPOINT
        )
        train(config_path, checkpoint)
        return
    if mode == "eval":
        marker = BASE / "eval_run.txt"
        run = Path(marker.read_text()) if marker.is_file() else newest_run()
        evaluate(run)
        return
    if mode == "all":
        config_path = verify_and_config()
        cfg = OmegaConf.load(config_path)
        checkpoint = (
            Path(RESUME_CHECKPOINT) if RESUME_CHECKPOINT else EPOCH9_CHECKPOINT
        )
        preflight(cfg, config_path, checkpoint)
        run = train(config_path, checkpoint)
        evaluate(run)
        return
    raise SystemExit(f"unknown mode: {mode}")


if __name__ == "__main__":
    main()
