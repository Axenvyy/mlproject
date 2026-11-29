# ODSS / DeepFense handover — complete bundle (v2)

Start with `docs/HANDOVER.md`.

Quick layout
  docs/          reports, progress logs, figures, results summary, document tools
  framework/     DeepFense source with the two new modules already registered
  experiments/   8 YAML configs + 6 cross-vocoder parquet splits
  scripts/       training, evaluation and diagnostic drivers
  metadata/      ODSS train/val/test metadata parquets
  runs/          per-run configs, logs, metrics and predictions (no checkpoints)
  logs/          runner stdout and artifact diagnostics
  original/      the original Colab notebook (provenance only)

Read first
  1. docs/DeepFense_ODSS_Report.pdf    15-page main report
  2. docs/RESULTS_SUMMARY.md           every run in one table
  3. docs/HANDOVER.md                  findings, bundles, reproduction, gotchas

This bundle is runnable but needs two external inputs:
  * the ODSS audio (~20 GB), with metadata/ and odss/ under ODSS_ROOT
  * model weights (optional, see docs/HANDOVER.md section 4.4)

Set paths with environment variables (defaults point at the original machine):
  DEEPFENSE_HOME, DEEPFENSE_PROJECT, ODSS_ROOT, ODSS_METADATA
