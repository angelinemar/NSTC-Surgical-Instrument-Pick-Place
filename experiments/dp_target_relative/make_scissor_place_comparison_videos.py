"""Turn the ten paired full-skill GIF records into side-by-side MP4 videos."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from workspace_root import workspace_root

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont


ROOT = workspace_root()
EVIDENCE = ROOT / 'datasets/DP_evaluation/scissor_free_place_v2_paired'
OUTPUT = EVIDENCE / 'SIDE_BY_SIDE_VIDEOS'
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


def trial_data(model: str, trial: int):
    folder = EVIDENCE / model / f'trial_{trial:02d}'
    result = json.loads((folder / 'result.json').read_text())
    if not result.get('trial_complete'):
        raise RuntimeError(f'Incomplete trial: {folder}')
    gifs = list(folder.glob('rollout_*.gif'))
    if len(gifs) != 1:
        raise RuntimeError(f'Expected one GIF: {folder}')
    steps = sum(1 for _ in (folder / 'actions.jsonl').open())
    return gifs[0], result, steps


def run():
    OUTPUT.mkdir(exist_ok=True)
    videos = []
    for trial in range(1, 11):
        old_gif, old, old_steps = trial_data('old', trial)
        new_gif, new, new_steps = trial_data('new', trial)
        if old['reset']['source'] != new['reset']['source']:
            raise RuntimeError(f'Trial {trial} does not share a test snapshot')
        if max(abs(a-b) for a,b in zip(old['vision_target_slot_b'], new['vision_target_slot_b'])) > 1e-5:
            raise RuntimeError(f'Trial {trial} does not share a visual target')
        out = OUTPUT / f'trial_{trial:02d}_OLD_vs_NEW.mp4'
        duration = max(old_steps, new_steps) * .02 + 1.0
        left = f'TRIAL {trial:02d}  |  OLD PLACE  |  {"SUCCESS" if old["place_success"] else "FAIL"}'
        right = f'TRIAL {trial:02d}  |  NEW PLACE  |  {"SUCCESS" if new["place_success"] else "FAIL"}'
        header = OUTPUT / f'trial_{trial:02d}_header.png'
        image = Image.new('RGB', (2688, 52), 'white')
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype(FONT, 26)
        draw.text((16, 10), left, font=font, fill='#142535')
        draw.text((1360, 10), right, font=font, fill='#142535')
        draw.line((1344, 0, 1344, 52), fill='#b9c5cc', width=2)
        image.save(header)
        filters = (
            f'[0:v]fps=10,tpad=stop_mode=clone:stop_duration=20[old];'
            f'[1:v]fps=10,tpad=stop_mode=clone:stop_duration=20[new];'
            f'[old][new]hstack=inputs=2:shortest=1,pad=iw:ih+52:0:52:white[base];'
            f'[base][2:v]overlay=0:0:shortest=0,format=yuv420p[v]'
        )
        if not out.exists():
            cmd = [FFMPEG, '-hide_banner', '-loglevel', 'error', '-y',
                   '-ignore_loop', '1', '-i', str(old_gif),
                   '-ignore_loop', '1', '-i', str(new_gif),
                   '-loop', '1', '-i', str(header),
                   '-filter_complex', filters, '-map', '[v]', '-t', f'{duration:.2f}',
                   '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20',
                   '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)]
            subprocess.run(cmd, check=True)
        videos.append(out)
        print(f'{trial:02d}/10 {out.name} ({out.stat().st_size/1024/1024:.1f} MB)', flush=True)
    concat = OUTPUT / 'concat.txt'
    concat.write_text(''.join(f"file '{video.name}'\n" for video in videos))
    combined = OUTPUT / 'ALL_10_TRIALS_OLD_vs_NEW.mp4'
    subprocess.run([FFMPEG, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat',
                    '-safe', '0', '-i', str(concat), '-c', 'copy',
                    '-movflags', '+faststart', str(combined)], cwd=OUTPUT, check=True)
    (OUTPUT / 'README.txt').write_text(
        'Side-by-side Scissor Place inference. Old checkpoint left, new checkpoint right.\n'
        'Both panels in each numbered trial use the same held-out test snapshot and\n'
        'the same camera-selected tray target. Frames are aligned by simulation time;\n'
        'a policy that finishes first holds its final frame while the other continues.\n'
        'The source GIFs sample every five 20 ms simulation steps (approximately 10 fps).\n'
        'These are complete Place-skill rollouts, starting with a held Scissor, not\n'
        'complete Pick-to-Place episodes. Old result: 3/10. New result: 7/10.\n'
    )
    print(f'Combined video: {combined} ({combined.stat().st_size/1024/1024:.1f} MB)', flush=True)


if __name__ == '__main__':
    run()
