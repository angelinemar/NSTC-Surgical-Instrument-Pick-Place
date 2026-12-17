"""Release a completed Isaac Sim recorder if Kit hangs during shutdown."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def recorder_pids(snapshot_dir: Path) -> list[int]:
    found = []
    marker = str(snapshot_dir).encode()
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmd = (proc / 'cmdline').read_bytes()
        except (OSError, PermissionError):
            continue
        if b'scripts/p4.py\x00record\x00' in cmd and marker in cmd:
            found.append(int(proc.name))
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--occupancy', type=int, choices=(2, 3, 4), required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    folder = root / f'snapshots_{args.occupancy}'
    log = root / f'record_{args.occupancy}.log'
    complete_since = None
    deadline = time.monotonic() + 36 * 3600
    while time.monotonic() < deadline:
        metrics = folder / 'run_metrics.json'
        try:
            saved = len(list((folder / 'place_policy/scissor').glob('episode_*.h5')))
            report = json.loads(metrics.read_text())
            complete = saved == 100 and report.get('success_count') == 100 and '[DONE]' in log.read_text(errors='replace')
        except (OSError, ValueError):
            complete = False
        pids = recorder_pids(folder)
        if complete:
            if not pids:
                print('Recorder exited after all 100 starts were verified', flush=True)
                return
            if complete_since is None:
                complete_since = time.monotonic()
                print(f'100 H5 starts verified; allowing 45 seconds for Kit shutdown: {pids}', flush=True)
            elif time.monotonic() - complete_since >= 45:
                for pid in pids:
                    try:
                        os.kill(pid, 9)
                        print(f'Stopped completed recorder stuck in Kit shutdown: {pid}', flush=True)
                    except ProcessLookupError:
                        pass
                return
        time.sleep(10)
    raise SystemExit('Watchdog expired before recorder completion')


if __name__ == '__main__':
    main()
