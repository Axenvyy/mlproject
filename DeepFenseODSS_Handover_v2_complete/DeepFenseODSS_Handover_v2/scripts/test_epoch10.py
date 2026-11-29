#!/usr/bin/env python
"""Evaluate ODSS checkpoints on the held-out test split.

Runs test.py for each checkpoint, verifies prediction rows against the test
metadata, and writes the same 5% operating-point diagnostic used for val.

Usage: python test_epoch10.py <run_dir> <checkpoint_name> [<run_dir> <checkpoint_name> ...]
"""
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path.home() / "deepfense-local"
DRIVE_ROOT = Path.home() / "Documents" / "DeepFenseODSS"
PARQUET_DIR = DRIVE_ROOT / "metadata-20261125T142350Z-1-001" / "metadata"
PROJECT_DIR = BASE / "deepfense-project"


def evaluate(run, checkpoint_name):
    run = Path(run)
    checkpoint = run / checkpoint_name
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    config = run / "config_local.yaml"
    if not config.is_file():
        config = run / "config.yaml"
    output = run / f"test_{datetime.now():%Y%m%d_%H%M%S_%f}"
    command = [
        sys.executable,
        "test.py",
        "--config",
        str(config),
        "--checkpoint",
        str(checkpoint),
        "--split",
        "test",
        "--output-dir",
        str(output),
    ]
    subprocess.run(
        command, cwd=PROJECT_DIR, check=True, env=dict(os.environ, PYTHONUNBUFFERED="1")
    )
    results = json.loads((output / "results.json").read_text())

    expected = pd.read_parquet(PARQUET_DIR / "odss_test.parquet")
    labels = expected.label.map({"spoof": 0, "bonafide": 1}).to_numpy()
    predictions = pd.read_csv(output / "results/predictions/ODSS_predictions.txt")
    if (
        len(predictions) != len(expected)
        or not predictions.ID_audio.astype(str)
        .reset_index(drop=True)
        .equals(expected.ID.astype(str).reset_index(drop=True))
        or not (predictions.label.to_numpy() == labels).all()
    ):
        raise ValueError("Prediction rows do not match test metadata.")

    scores = (predictions.score_class1 - predictions.score_class0).to_numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite test scores.")
    spoof, genuine = scores[labels == 0], scores[labels == 1]
    threshold = np.sort(spoof)[::-1][int(len(spoof) * 0.05)]
    operating_point = {
        "diagnostic": "in-sample; not independently validated",
        "split": "test",
        "checkpoint": str(checkpoint),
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
    print(json.dumps({
        "checkpoint": str(checkpoint),
        "results": results,
        "operating_point_5pct": operating_point,
        "output": str(output),
    }, indent=2), flush=True)


def main():
    args = sys.argv[1:]
    if len(args) < 2 or len(args) % 2:
        raise SystemExit(__doc__)
    for run, name in zip(args[0::2], args[1::2]):
        evaluate(run, name)


if __name__ == "__main__":
    main()
