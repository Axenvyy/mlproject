#!/usr/bin/env python
"""Tail a DeepFense train.log and append training progress to a markdown doc.

Watches outputs/<exp_name>_*/train.log until the training PID exits, recording:
  - batch checkpoints every N batches (default 250)
  - per-epoch average train loss
  - per-epoch validation metrics
  - best-checkpoint saves

Usage: watch_progress.py --exp NAME --doc FILE --pid PID [--batch-every 250]
"""
import argparse
import os
import re
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(os.environ.get("ODSS_ROOT", Path.home() / "Documents" / "DeepFenseODSS"))


def find_log(exp_name):
    candidates = sorted(
        (p for p in (ROOT / "outputs").glob(f"{exp_name}*/train.log")),
        key=lambda p: p.stat().st_mtime,
    )
    return candidates[-1] if candidates else None


def append(doc, line):
    with open(doc, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--doc", required=True)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--batch-every", type=int, default=250)
    parser.add_argument("--from-end", action="store_true",
                        help="skip lines already in the log when the watcher starts")
    args = parser.parse_args()

    doc = Path(args.doc)
    print(f"watching exp={args.exp} pid={args.pid} -> {doc}", flush=True)

    log = None
    offset = 0
    while log is None:
        if not Path(f"/proc/{args.pid}").exists():
            print("training process exited before a log appeared", flush=True)
            return
        log = find_log(args.exp)
        if log is None:
            time.sleep(10)

    append(doc, f"\n### Live training log\n")
    print(f"log: {log}", flush=True)

    buffer = ""
    last_status = time.time()
    while True:
        if log.exists():
            with open(log, "r", encoding="utf-8", errors="replace") as f:
                f.seek(offset)
                chunk = f.read()
                offset = f.tell()
            buffer += chunk
            lines = re.split(r"[\r\n]+", buffer)
            buffer = lines.pop() if lines else ""
            for line in lines:
                ts = datetime.now().strftime("%H:%M:%S")
                if "--- Epoch " in line and "Summary" in line:
                    epoch = line.split("Epoch ")[1].split(" ")[0]
                    append(doc, f"\n**Epoch {epoch}**")
                elif "Average Train Loss:" in line:
                    append(doc, f"- {ts} train loss: {line.split('Average Train Loss:')[1].strip()}")
                elif "End-of-Epoch Validation" in line:
                    epoch = line.split("(Epoch ")[1].split(")")[0]
                    append(doc, f"- {ts} validation (epoch {epoch}):")
                elif "Average Metrics:" in line:
                    append(doc, f"  - {ts} {line.split('Average Metrics:')[1].strip()}")
                elif "Saved BEST checkpoint" in line:
                    append(doc, f"  - {ts} saved new best checkpoint")
                elif "Running Avg Loss=" in line:
                    m = re.search(r"\[Epoch (\d+)\] \[Batch (\d+)\] Running Avg Loss=([0-9.]+) LR=([0-9.]+)", line)
                    if m and int(m.group(2)) % args.batch_every == 0:
                        append(
                            doc,
                            f"- {ts} epoch {m.group(1)} batch {m.group(2)}: "
                            f"avg loss {m.group(3)} (lr {m.group(4)})",
                        )
            if time.time() - last_status > 600:
                append(doc, f"- {datetime.now():%H:%M:%S} (still running; log at {log})")
                last_status = time.time()
        if not Path(f"/proc/{args.pid}").exists():
            time.sleep(15)
            with open(log, "r", encoding="utf-8", errors="replace") as f:
                f.seek(offset)
                extra = f.read()
            if extra.strip():
                append(doc, f"- {datetime.now():%H:%M:%S} final log tail: {extra.strip().splitlines()[-1]}")
            append(doc, f"- {datetime.now():%H:%M:%S} training process finished")
            return
        time.sleep(15)


if __name__ == "__main__":
    main()
