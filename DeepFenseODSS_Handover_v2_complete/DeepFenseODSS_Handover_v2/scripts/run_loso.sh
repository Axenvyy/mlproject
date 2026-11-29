#!/bin/bash
# Leave-one-TTS-system-out: held-out fastpitch, then held-out vits.
set -u
B=/home/arch/deepfense-local
V=$B/venv/bin/python
DOC=/home/arch/Documents/DeepFenseODSS/docs/PROGRESS_loso_generalization.md
OUT=/home/arch/Documents/DeepFenseODSS/outputs
mkdir -p "$B/logs"

run_one () {
  local cfg="$1" exp="$2" tag="$3"
  echo "[$tag] start $(date)"
  "$V" "$B/run_experiment.py" train --config "$cfg" > "$B/logs/${tag}_train.out" 2>&1 &
  local pid=$!
  setsid nohup "$V" "$B/watch_progress.py" --exp "$exp" --doc "$DOC" --pid "$pid" --from-end \
      > "$B/logs/${tag}_watch.out" 2>&1 < /dev/null &
  wait "$pid"
  local rc=$?
  echo "[$tag] training exited rc=$rc $(date)"
  if [ "$rc" -ne 0 ]; then echo "[$tag] FAILED"; return 1; fi
  local run
  run=$(ls -dt "$OUT/${exp}_"* 2>/dev/null | head -1)
  echo "[$tag] run=$run"
  "$V" "$B/run_experiment.py" eval --run "$run" > "$B/logs/${tag}_eval.out" 2>&1
  echo "[$tag] eval rc=$? $(date)"
  "$V" "$B/run_experiment.py" test --run "$run" > "$B/logs/${tag}_test.out" 2>&1
  echo "[$tag] test rc=$? $(date)"
}

run_one /home/arch/Documents/DeepFenseODSS/experiments/loso_heldout_fastpitch_e12.yaml \
        ODSS_PhaseMFCC_SEResNet_LOSO_heldout_fastpitch_E12 loso_fastpitch || exit 1
run_one /home/arch/Documents/DeepFenseODSS/experiments/loso_heldout_vits_e12.yaml \
        ODSS_PhaseMFCC_SEResNet_LOSO_heldout_vits_E12 loso_vits || exit 1
echo "ALL DONE $(date)"
