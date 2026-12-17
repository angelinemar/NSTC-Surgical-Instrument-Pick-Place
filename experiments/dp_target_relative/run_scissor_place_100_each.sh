#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
ROOT="${NSTC_WORKSPACE_ROOT:-$(cd -- "$REPO/../.." && pwd)}"
export NSTC_WORKSPACE_ROOT="$ROOT"
export NSTC_REPO_ROOT="$REPO"
OLD="$ROOT/datasets/DP_evaluation/scissor_place_occupancy_2_3_4_20261202"
OUT="$ROOT/datasets/DP_evaluation/scissor_place_occupancy_100_each_20261204"
ISAAC="$ROOT/.venv-isaacsim6/bin/python"
DP="$ROOT/.venv-dp/bin/python"
export OMNI_KIT_ACCEPT_EULA=yes
export PYTHONPATH="$REPO:$REPO/experiments:$ROOT/versions/6.0:$ROOT/versions/6.0/compat"

status() {
  "$DP" - "$OUT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
print('SCISSOR PLACE | 100 held-out starts per occupancy | trained checkpoint')
print(f'Output: {root}')
for count in (2, 3, 4):
    recorded = len(list((root / f'snapshots_{count}' / 'place_policy/scissor').glob('episode_*.h5')))
    folder = root / f'inference_{count}'
    rows = list(folder.glob('trial_*/result.json'))
    valid = []
    for path in rows:
        try:
            row = json.loads(path.read_text())
            if row.get('trial_complete') and row.get('place_success') is not None:
                valid.append(row)
        except (OSError, ValueError):
            pass
    wins = sum(bool(x['place_success']) for x in valid)
    print(f'{count} occupied: starts {recorded}/100 | inference {len(valid)}/100 | success {wins}/{len(valid)}' if valid else f'{count} occupied: starts {recorded}/100 | inference 0/100')
PY
}

case "${1:-run}" in
  status) status; exit 0 ;;
  run) ;;
  *) echo "Usage: $0 [run|status]" >&2; exit 2 ;;
esac

mkdir -p "$OUT"
for count in 2 3 4; do
  if [[ -f "$OLD/session_${count}.json" ]]; then
    cp --update=none "$OLD/session_${count}.json" "$OUT/session_${count}.json"
  elif [[ "$count" == 4 && ! -f "$OUT/session_4.json" ]]; then
    cat > "$OUT/session_4.json" <<'JSON'
{
  "target": "scissor",
  "mode": "auto",
  "collection": "random",
  "tray_mode": "manual",
  "tray_objects": ["scalpel", "love_retractor", "kelly", "scalpel_type2"],
  "auto_start": true
}
JSON
  fi
  snapshots="$OUT/snapshots_${count}"
  recorded=$(find "$snapshots/place_policy/scissor" -maxdepth 1 -name 'episode_*.h5' -type f 2>/dev/null | wc -l || true)
  if (( recorded < 100 )); then
    resume=()
    if [[ -f "$snapshots/scene_manifest.json" ]]; then resume=(--resume); fi
    echo "Recording ${count} occupied: ${recorded}/100 already present" | tee -a "$OUT/runner.log"
    if ! (
      cd "$ROOT/versions/6.0"
      "$ISAAC" "$REPO/scripts/p4.py" record \
        --object scissor --episodes 100 --record_mode place --camera-size 448 \
        --randomization train --randomization-seed "$((2000 + count))" \
        --distractor-min 4 --distractor-max 4 \
        --dataset-purpose dp --dataset-split test --tray-occupancy manual \
        --session-config "$OUT/session_${count}.json" --max-attempts 1000 \
        --out_dir "$snapshots" --shutdown-mode verified-exit --headless "${resume[@]}"
    ) >"$OUT/record_${count}.log" 2>&1; then
      # Isaac Kit can return a nonzero shutdown code after committing every H5.
      # Trust only the number of completed episode files, never the exit code alone.
      recorded_after=$(find "$snapshots/place_policy/scissor" -maxdepth 1 -name 'episode_*.h5' -type f | wc -l)
      if (( recorded_after < 100 )); then
        echo "Recording stopped early: ${recorded_after}/100 starts for occupancy ${count}" | tee -a "$OUT/runner.log" >&2
        exit 1
      fi
      echo "Recorder returned nonzero during shutdown; all 100 H5 starts are present" | tee -a "$OUT/runner.log"
    fi
  fi
  status | tee -a "$OUT/runner.log"
  completed=0
  if [[ -f "$OUT/inference_${count}/summary.json" ]]; then
    completed=$("$DP" - "$OUT/inference_${count}/summary.json" <<'PY'
import json,sys
print(int(json.load(open(sys.argv[1])).get('attempts',0)))
PY
)
  fi
  if (( completed < 100 )); then
    echo "Evaluating ${count} occupied" | tee -a "$OUT/runner.log"
    "$DP" "$REPO/experiments/dp_target_relative/benchmark_scissor_place_occupancy.py" \
      --root "$OUT" --occupancy "$count" --limit 100 \
      >"$OUT/benchmark_${count}.log" 2>&1
  fi
  status | tee -a "$OUT/runner.log"
done
echo 'COMPLETE: all 300 evaluations finished' | tee -a "$OUT/runner.log"
