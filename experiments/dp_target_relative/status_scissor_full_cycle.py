"""Short, human-readable status for the ongoing 100-episode benchmark."""
from __future__ import annotations

import json
import argparse
from pathlib import Path
from workspace_root import workspace_root

ROOT = workspace_root()
DEFAULT_FOLDER = ROOT / "datasets/DP_evaluation/scissor_full_cycle_repo_v1"


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_FOLDER)
    folder = parser.parse_args().root
    report = read_json(folder / "summary.json")
    watchdog = read_json(folder / "watchdog_status.json")
    trials = sorted(folder.glob("trial_[0-9][0-9][0-9]"))
    active = [p.name for p in trials if not read_json(p / "result.json").get("trial_complete")]
    n = int(report.get("completed", 0))
    print(f"SCISSOR FULL CYCLE  |  {n}/100 valid episodes")
    print("FSM approach → trained Pick → camera-selected tray target → trained Place")
    print("Checkpoint selection: best validation epoch; release hashes in repo models/MODEL_MANIFEST.json")
    print()
    print(f"Pick success:       {report.get('pick_success',0)}/{n}")
    print(f"Place success:      {report.get('place_success',0)}/{report.get('place_started',0)} started")
    print(f"Full-cycle success: {report.get('full_cycle_success',0)}/{n}")
    for occupied in ("3", "4"):
        done = report.get("occupancy_attempts", {}).get(occupied, 0)
        won = report.get("occupancy_success", {}).get(occupied, 0)
        print(f"Tray with {occupied} other tools: {won}/{done} full success")
    print(f"Invalid pre-policy attempts, retried and excluded: {report.get('invalid_setup_attempts',0)}")
    print()
    print("Observed failure conditions:")
    for name, count in sorted(report.get("observed_failure_conditions", {}).items(),
                              key=lambda item: (-item[1], item[0])):
        print(f"  {count:3}  {name}")
    print()
    print(f"Running trial: {'COMPLETE' if n >= 100 else ', '.join(active) if active else 'between trials'}")
    watchdog_state = 'COMPLETE' if n >= 100 else 'ACTIVE' if watchdog.get('benchmark_alive') else 'check watchdog_status.json'
    print(f"Watchdog: {watchdog_state} | restarts {watchdog.get('restart_count',0)}")
    print(f"Recordings: {len(list(folder.glob('trial_*/rollout_*.gif')))} GIF,"
          f" {len(list(folder.glob('trial_*/rollout_*.mp4')))} MP4")
    print(f"Gallery: {folder / 'GIF_INDEX.html'}")
    print(f"Plots: {folder / 'outcome_locations_2d.png'}")
    print(f"Failure table: {folder / 'failure_locations.csv'}")


if __name__ == "__main__":
    main()
