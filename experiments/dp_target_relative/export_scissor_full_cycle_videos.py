"""Convert each finished full-cycle GIF to an MP4 without touching trial results.

The optional watch mode follows a running benchmark. Incomplete GIFs are
retried on the next scan. The MP4 is replaced atomically after ffmpeg succeeds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time

import imageio_ffmpeg

from workspace_root import workspace_root

ROOT = workspace_root()
DEFAULT_ROOT = ROOT / "datasets/DP_evaluation/scissor_full_cycle_repo_v1"


def convert(folder: Path) -> tuple[int, int]:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    done = 0
    pending = 0
    for trial in sorted(folder.glob("trial_[0-9][0-9][0-9]")):
        result = trial / "result.json"
        if not result.exists():
            continue
        try:
            row = json.loads(result.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not row.get("trial_complete"):
            continue
        gifs = list(trial.glob("rollout_*.gif"))
        if len(gifs) != 1:
            pending += 1
            continue
        gif = gifs[0]
        video = gif.with_suffix(".mp4")
        if video.exists() and video.stat().st_size > 0:
            done += 1
            continue
        temp = gif.with_name(gif.stem + ".partial.mp4")
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(gif),
                   "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                   "-movflags", "+faststart", str(temp)]
        outcome = subprocess.run(command, capture_output=True, text=True)
        if outcome.returncode == 0 and temp.exists() and temp.stat().st_size > 0:
            temp.replace(video)
            done += 1
            print(f"MP4 saved: {video.relative_to(folder)}", flush=True)
        else:
            temp.unlink(missing_ok=True)
            pending += 1
            print(f"MP4 pending: {gif.relative_to(folder)}: {outcome.stderr[-300:]}", flush=True)
    return done, pending


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    folder = args.root.resolve()
    while True:
        done, pending = convert(folder)
        print(f"Videos {done}/100, pending conversion {pending}", flush=True)
        if not args.watch or done >= 100:
            return
        time.sleep(15)


if __name__ == "__main__":
    main()
