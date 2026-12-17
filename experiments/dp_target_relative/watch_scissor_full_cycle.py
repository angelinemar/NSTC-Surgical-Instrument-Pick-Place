"""Keep one resumable Scissor benchmark running until 100 valid episodes finish.

This watchdog observes an already-running PID first. If that runner exits early,
it resumes from completed trial folders. It never starts a second runner while
the observed PID is alive. Repeated no-progress exits are logged and stopped.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from workspace_root import workspace_root

REPO = Path(__file__).resolve().parents[2]
ROOT = workspace_root()
OUTPUT = ROOT / "datasets/DP_evaluation/scissor_full_cycle_repo_v1"


def alive(pid: int) -> bool:
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
    except OSError:
        return False
    return b"benchmark_scissor_full_cycle_100.py --limit 100" in args


def completed(folder: Path) -> int:
    try:
        return int(json.loads((folder / "summary.json").read_text())["completed"])
    except (OSError, ValueError, KeyError):
        return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-pid", type=int, required=True)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    folder = args.root.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    log_path = folder / "watchdog.log"
    status_path = folder / "watchdog_status.json"
    pid = args.existing_pid
    last = completed(folder)
    no_progress_exits = 0
    attempt = 0
    while True:
        count = completed(folder)
        if count > last:
            last = count
            no_progress_exits = 0
        state = {"benchmark_pid": pid, "benchmark_alive": alive(pid),
                 "completed_valid": count, "target_valid": 100,
                 "restart_count": attempt, "no_progress_exits": no_progress_exits,
                 "updated_unix": time.time()}
        status_path.write_text(json.dumps(state, indent=2) + "\n")
        if count >= 100:
            with log_path.open("a") as log:
                log.write(f"{time.ctime()}: complete: 100 valid episodes\n")
            return
        if alive(pid):
            time.sleep(15)
            continue
        no_progress_exits += 1
        if no_progress_exits > 5:
            with log_path.open("a") as log:
                log.write(f"{time.ctime()}: stopped after five exits without a new valid episode; inspect latest trial log\n")
            status_path.write_text(json.dumps({**state, "benchmark_alive": False,
                                               "needs_attention": True}, indent=2) + "\n")
            return
        attempt += 1
        with log_path.open("a") as log:
            log.write(f"{time.ctime()}: runner exited at {count}/100; resuming attempt {attempt}\n")
        env = os.environ.copy()
        env.pop("P4_SESSION_CONFIG", None)
        runner_log = folder / f"runner_resume_{attempt:02d}.log"
        command = [str(Path(os.environ.get('NSTC_ISAAC_PYTHON',ROOT/'.venv-isaacsim6/bin/python'))),
                   str(REPO/'experiments/dp_target_relative/benchmark_scissor_full_cycle_100.py'),
                   '--limit','100','--root',str(folder)]
        with runner_log.open("w") as output:
            process = subprocess.Popen(command, cwd=ROOT, env=env,
                                       stdout=output, stderr=subprocess.STDOUT)
            pid = process.pid
            process.wait()


if __name__ == "__main__":
    main()
