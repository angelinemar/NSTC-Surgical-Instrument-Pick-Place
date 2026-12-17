#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
ROOT="${NSTC_WORKSPACE_ROOT:-}"
if [[ -z "$ROOT" ]]; then
  for candidate in "$REPO/.." "$REPO/../.." "$REPO/../../.."; do
    if [[ -d "$candidate/datasets" && -d "$candidate/versions/6.0" ]]; then
      ROOT="$(cd -- "$candidate" && pwd)"
      break
    fi
  done
fi
if [[ -z "$ROOT" ]]; then echo 'Set NSTC_WORKSPACE_ROOT to the NSTC workspace.' >&2; exit 1; fi
export NSTC_WORKSPACE_ROOT="$ROOT"
export NSTC_REPO_ROOT="$REPO"
DATA="$ROOT/datasets/DP datasets/NSTC/DP_scissor_free_place_v2"
RUNS="$ROOT/datasets/DP_training/runs"
PICK="$REPO/models/dp/target_relative/target_relative_dp_scissor_v1_20261103/checkpoint_best.pt"
ISAAC="$ROOT/.venv-isaacsim6/bin/python"
DP="$ROOT/.venv-dp/bin/python"
export PYTHONPATH="$REPO:$REPO/experiments:$ROOT/versions/6.0:$ROOT/versions/6.0/compat"
export OMNI_KIT_ACCEPT_EULA=yes
export MPLCONFIGDIR="$ROOT/.cache/matplotlib_scissor_free_place"
mkdir -p "$MPLCONFIGDIR"

usage() {
  cat <<'EOF'
Usage: ./scripts/launchers/run_scissor_free_place6.sh record|audit|train|status|eval-one|eval-paired|all [args]

  record          Collect 100 successful Scissor Place demonstrations, 70/20/10 split.
                  Existing successful episodes resume without being replaced.
  audit           Verify H5, stage coverage, split counts, and target diversity.
  train [name]    Train a fresh Scissor Place checkpoint after audit; W&B enabled.
  status          Print recorded episode counts and recent log lines.
  eval-one CKPT   Run one held-out test snapshot with live tray vision and trained DP.
  eval-paired CKPT Compare old/new Place checkpoints on all ten held-out starts.
  all             Record, audit, train, and run one held-out evaluation in order.

Scissor Pick checkpoint is frozen; only Scissor Place is retrained here.
EOF
}

case "${1:-}" in
  help|-h|--help) usage; exit 0 ;;
  record)
    mkdir -p "$(dirname "$DATA")"
    resume=()
    if [[ -f "$DATA/scene_manifest.json" ]]; then
      resume=(--resume)
    fi
    cd "$ROOT/versions/6.0"
    exec "$ISAAC" "$REPO/scripts/p4.py" record \
      --object scissor --episodes 100 --record_mode place --camera-size 448 \
      --randomization train --distractor-min 4 --distractor-max 4 \
      --dataset-purpose dp --dataset-split auto --tray-occupancy random \
      --scissor-free-place --max-attempts 1000 --out_dir "$DATA" --headless \
      "${resume[@]}"
    ;;
  audit)
    # Each episode already passed the full RGB/H5 audit before its commit.
    # Here verify cross-episode splits, target diversity, and stage coverage.
    "$DP" "$REPO/experiments/dp_target_relative/audit_scissor_free_place.py" "$DATA"
    echo 'Corpus audit: PASS. Each committed H5 passed the recorder full-frame audit.'
    ;;
  train)
    "$0" audit
    name="${2:-scissor_free_place_v2_$(date +%Y%m%d_%H%M%S)}"
    output="$RUNS/$name"
    if [[ -e "$output" ]]; then
      echo "Run directory already exists: $output" >&2
      exit 2
    fi
    exec "$DP" "$REPO/experiments/dp_target_relative/train_family.py" \
      --instrument scissor --skill place --dataset-root "$DATA" --free-place \
      --epochs 100 --batch-size 128 --patience 15 --lr 0.0001 --wandb \
      --output "$output"
    ;;
  status)
    total=0
    for split in train valid test; do
      if [[ -d "$DATA/$split/place_policy/scissor" ]]; then
        count=$(find "$DATA/$split/place_policy/scissor" -maxdepth 1 -name 'episode_*.h5' -type f | wc -l)
      else
        count=0
      fi
      echo "$split: $count episodes"
      total=$((total+count))
    done
    echo "committed: $total/100"
    log="$ROOT/datasets/DP datasets/NSTC/scissor_free_place_v2_full_pipeline.log"
    if [[ -f "$log" ]]; then
      latest_stage=$(rg '\[P4 ACTIVE STAGE\]' "$log" | tail -1 || true)
      latest_result=$(rg '\[RESULT\]' "$log" | tail -1 || true)
      latest_error=$(rg 'Traceback|ATTEMPT_BUDGET_EXHAUSTED|CUDA out of memory' "$log" | tail -1 || true)
      [[ -z "$latest_stage" ]] || echo "$latest_stage"
      [[ -z "$latest_result" ]] || echo "$latest_result"
      [[ -z "$latest_error" ]] || echo "ERROR: $latest_error"
      echo "log: $log"
    fi
    ;;
  eval-one)
    checkpoint="${2:?Supply the new Place checkpoint path}"
    [[ -f "$checkpoint" ]] || { echo "Missing checkpoint: $checkpoint" >&2; exit 2; }
    snapshot=$(find "$DATA/test/place_policy/scissor" -maxdepth 1 -name 'episode_*.h5' -type f | sort | head -1)
    [[ -n "$snapshot" ]] || { echo 'No held-out test snapshot' >&2; exit 2; }
    output="$ROOT/datasets/DP_evaluation/scissor_free_place_v2/$(date +%Y%m%d_%H%M%S)"
    cd "$ROOT/versions/6.0"
    exec "$ISAAC" "$REPO/evaluation/dp_trial.py" --snapshot "$snapshot" --snapshot-split test \
      --skill place --pick "$PICK" --place "$checkpoint" --object scissor --mode grid \
      --seed 42 --output "$output" --max-steps 400 --vision-tray-target \
      --tray-target-source observed_free_space --headless
    ;;
  eval-paired)
    checkpoint="${2:?Supply the new Place checkpoint path}"
    exec "$DP" "$REPO/experiments/dp_target_relative/benchmark_scissor_free_place.py" \
      --new-place "$checkpoint"
    ;;
  all)
    name="${2:-scissor_free_place_v2_$(date +%Y%m%d_%H%M%S)}"
    "$0" record
    "$0" audit
    "$0" train "$name"
    "$0" eval-one "$RUNS/$name/checkpoint_best.pt"
    ;;
  *) usage; exit 2;;
esac
