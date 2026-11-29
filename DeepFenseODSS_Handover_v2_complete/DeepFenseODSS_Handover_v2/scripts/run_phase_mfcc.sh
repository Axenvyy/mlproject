#!/bin/bash
# Sequential run of candidate 6b (phase) then 6a (magnitude).
set -u
B=/home/arch/deepfense-local
V=$B/venv/bin/python
DOC=/home/arch/Documents/DeepFenseODSS/docs/PROGRESS_phase_mfcc_seresnet.md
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
  if [ "$rc" -ne 0 ]; then
    echo "[$tag] training failed; skipping eval/test"; return 1
  fi
  local run
  run=$(ls -dt "$OUT/${exp}_"* 2>/dev/null | head -1)
  echo "[$tag] run=$run"
  "$V" "$B/run_experiment.py" eval --run "$run" > "$B/logs/${tag}_eval.out" 2>&1
  echo "[$tag] eval rc=$? $(date)"
  "$V" "$B/run_experiment.py" test --run "$run" > "$B/logs/${tag}_test.out" 2>&1
  echo "[$tag] test rc=$? $(date)"
}

run_one /home/arch/Documents/DeepFenseODSS/experiments/phase_mfcc_seresnet_phase_e12.yaml \
        ODSS_PhaseMFCC_SEResNet_Phase_E12 phasemfcc_phase || exit 1

run_one /home/arch/Documents/DeepFenseODSS/experiments/phase_mfcc_seresnet_mag_e12.yaml \
        ODSS_PhaseMFCC_SEResNet_Mag_E12 phasemfcc_mag || exit 1

echo "ALL DONE $(date)"
