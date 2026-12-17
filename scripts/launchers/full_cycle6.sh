#!/usr/bin/env bash
# Scissor full cycle: simulator FSM setup, RF-DETR B, trained Pick and Place.
set -euo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
workspace="${NSTC_WORKSPACE_ROOT:-}"
if [[ -z "$workspace" ]]; then
    for candidate in "$repo/.." "$repo/../.." "$repo/../../.."; do
        if [[ -d "$candidate/datasets" && -d "$candidate/versions/6.0" ]]; then
            workspace="$(cd -- "$candidate" && pwd)"
            break
        fi
    done
fi
if [[ -z "$workspace" ]]; then
    echo 'Set NSTC_WORKSPACE_ROOT to the directory containing datasets and versions/6.0.' >&2
    exit 1
fi
export NSTC_WORKSPACE_ROOT="$workspace"
export NSTC_REPO_ROOT="$repo"
export NSTC_ISAAC_PYTHON="${NSTC_ISAAC_PYTHON:-$workspace/.venv-isaacsim6/bin/python}"
export NSTC_DP_PYTHON="${NSTC_DP_PYTHON:-$workspace/.venv-dp/bin/python}"
if [[ -z "${NSTC_RFDETR_PYTHON:-}" ]]; then
    if [[ -x "$repo/.venv-rfdetr/bin/python" ]]; then
        export NSTC_RFDETR_PYTHON="$repo/.venv-rfdetr/bin/python"
    else
        export NSTC_RFDETR_PYTHON="$workspace/NSTC-Surgical-Instrument-Pick-Place/.venv-rfdetr/bin/python"
    fi
fi
output="${NSTC_FULL_CYCLE_OUTPUT:-$workspace/datasets/DP_evaluation/scissor_full_cycle_repo_v1}"
command="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi

usage() {
    cat <<'EOF'
Usage: scripts/launchers/full_cycle6.sh check|run|status|plot|export [options]
  check                 Verify local simulator, Python environments and released models.
  run [--limit N]       Run or resume N Scissor trials (default 100); logs stay in output.
  status                Show completed Pick, Place and full-cycle counts.
  plot                  Regenerate outcome/failure charts from completed trials.
  export                Build the GIF/MP4 evidence gallery from completed trials.

Set NSTC_FULL_CYCLE_OUTPUT to use another result folder. The benchmark freezes
checkpoint and code hashes in plan.json; never reuse a folder after changing them.
EOF
}

check_file() {
    if [[ ! -f "$1" ]]; then echo "Missing: $1" >&2; return 1; fi
    if [[ "$(stat -c %s -- "$1")" -lt 300 ]] && grep -q '^version https://git-lfs.github.com/spec/v1' -- "$1"; then
        echo "Git LFS pointer only: $1 (run git lfs pull)" >&2
        return 1
    fi
}

check_runtime() {
    for python in "$NSTC_ISAAC_PYTHON" "$NSTC_DP_PYTHON" "$NSTC_RFDETR_PYTHON"; do
        if [[ ! -x "$python" ]]; then echo "Missing Python: $python" >&2; return 1; fi
    done
    if [[ ! -f "$workspace/versions/6.0/compat/phase3_shared_env_cfg.py" ]]; then
        echo 'Missing Isaac Sim 6 workspace code: versions/6.0/compat/phase3_shared_env_cfg.py' >&2
        return 1
    fi
    for model in \
        "$repo/models/object_detection/B/checkpoint_best_total.pth" \
        "$repo/models/dp/target_relative/target_relative_dp_scissor_v1_20261103/checkpoint_best.pt" \
        "$repo/models/dp/free_place/scissor_free_place_v2_20261129/checkpoint_best.pt"; do
        check_file "$model"
    done
    python3 "$repo/scripts/launchers/verify_release_models.py"
    echo "Workspace: $workspace"
    echo "Code: $repo"
    echo "Isaac: $NSTC_ISAAC_PYTHON"
    echo "DP: $NSTC_DP_PYTHON"
    echo "RF-DETR: $NSTC_RFDETR_PYTHON"
    echo "Output: $output"
    echo 'Ready: hybrid full-cycle Scissor benchmark (FSM setup uses simulator pose).'
}

case "$command" in
    check) check_runtime ;;
    run)
        check_runtime
        mkdir -p -- "$output"
        "$NSTC_ISAAC_PYTHON" "$repo/experiments/dp_target_relative/benchmark_scissor_full_cycle_100.py" \
            --root "$output" "$@" 2>&1 | tee -a "$output/runner.log"
        ;;
    status) "$NSTC_DP_PYTHON" "$repo/experiments/dp_target_relative/status_scissor_full_cycle.py" --root "$output" ;;
    plot) "$NSTC_DP_PYTHON" "$repo/experiments/dp_target_relative/plot_scissor_full_cycle.py" "$output" ;;
    export) "$NSTC_DP_PYTHON" "$repo/experiments/dp_target_relative/export_scissor_full_cycle_videos.py" --root "$output" ;;
    help|-h|--help) usage ;;
    *) usage >&2; exit 2 ;;
esac
