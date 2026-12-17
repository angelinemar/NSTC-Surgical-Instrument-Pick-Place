"""Create one complete MP4 per evaluated Place trial and one 10-trial reel per tray count."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--occupancy", type=int, choices=(2, 3, 4), required=True)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    run = args.root.resolve() / f"inference_{args.occupancy}"
    out = run / "videos"
    out.mkdir(parents=True, exist_ok=True)
    clips = []
    for index in range(1, args.limit + 1):
        trial = run / f"trial_{index:02d}"
        result_file = trial / "result.json"
        if not result_file.exists():
            raise FileNotFoundError(result_file)
        result = json.loads(result_file.read_text())
        if not result.get("trial_complete"):
            raise RuntimeError(f"Incomplete trial: {trial}")
        source = list(trial.glob("rollout_*.gif"))
        if len(source) != 1:
            raise RuntimeError(f"Expected one complete GIF: {trial}")
        label = "SUCCESS" if result["place_success"] else "FAIL"
        header = out / f"trial_{index:02d}_header.png"
        image = Image.new("RGB", (1344, 56), "white")
        draw = ImageDraw.Draw(image)
        draw.text((20, 12), f"SCISSOR PLACE | {args.occupancy} IN TRAY | TRIAL {index:02d} | {label}",
                  font=ImageFont.truetype(FONT, 26), fill="#162335")
        image.save(header)
        clip = out / f"trial_{index:02d}_{label}.mp4"
        if not clip.exists():
            with Image.open(source[0]) as gif:
                duration = 0.0
                for frame_index in range(gif.n_frames):
                    gif.seek(frame_index)
                    duration += gif.info.get("duration", 100) / 1000.0
            frame_limit = max(1, math.ceil(duration * 10))
            filters = "[0:v]fps=10,pad=iw:ih+56:0:56:white[base];[base][1:v]overlay=0:0:shortest=1,format=yuv420p[v]"
            subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                            "-ignore_loop", "1", "-i", str(source[0]),
                            "-loop", "1", "-i", str(header),
                            "-filter_complex", filters, "-map", "[v]", "-frames:v", str(frame_limit),
                            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(clip)], check=True)
        clips.append(clip)
        print(f"Video {index}/{args.limit}: {clip.name}", flush=True)
    listing = out / "concat.txt"
    listing.write_text("".join(f"file '{clip.name}'\n" for clip in clips))
    combined = out / f"ALL_{args.limit}_TRIALS_OCCUPANCY_{args.occupancy}.mp4"
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat",
                    "-safe", "0", "-i", str(listing), "-c", "copy", "-movflags", "+faststart",
                    str(combined)], cwd=out, check=True)
    print(combined, flush=True)


if __name__ == "__main__":
    main()
