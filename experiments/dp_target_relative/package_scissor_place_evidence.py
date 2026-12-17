"""Package all paired Scissor Place rollouts as a portable evidence gallery."""
from __future__ import annotations

import csv
import html
import json
import os
from pathlib import Path
from workspace_root import workspace_root

from PIL import Image


ROOT = workspace_root()
SOURCE = ROOT / 'datasets/DP_evaluation/scissor_free_place_v2_paired'
OUTPUT = SOURCE / 'ALL_20_PLACE_EPISODES'


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    rows = []
    for trial in range(1, 11):
        pair = {}
        for model in ('old', 'new'):
            src_dir = SOURCE / model / f'trial_{trial:02d}'
            result = json.loads((src_dir / 'result.json').read_text())
            if not result.get('trial_complete'):
                raise RuntimeError(f'Incomplete trial: {src_dir}')
            gifs = list(src_dir.glob('rollout_*.gif'))
            if len(gifs) != 1:
                raise RuntimeError(f'Expected one GIF in {src_dir}, found {len(gifs)}')
            gif = gifs[0]
            outcome = 'SUCCESS' if result['place_success'] else 'FAIL'
            if gif.stem != f'rollout_{outcome}':
                raise RuntimeError(f'Outcome mismatch: {gif}')
            actions = sum(1 for _ in (src_dir / 'actions.jsonl').open())
            with Image.open(gif) as image:
                frames = image.n_frames
                size = f'{image.width}x{image.height}'
            expected_min = (actions - 1) // 5 + 1
            if frames < expected_min:
                raise RuntimeError(f'GIF does not cover entire episode: {gif}, {frames} frames, {actions} actions')
            name = f'{model.upper()}_trial_{trial:02d}_{outcome}.gif'
            dst = OUTPUT / name
            if dst.exists():
                if not os.path.samefile(gif, dst):
                    raise RuntimeError(f'Unexpected existing file: {dst}')
            else:
                os.link(gif, dst)
            pair[model] = name
            rows.append({
                'trial': trial, 'model': model, 'outcome': outcome,
                'sim_steps': actions, 'sim_seconds': f'{actions * .02:.2f}',
                'gif_frames': frames, 'gif_size': size, 'gif': name,
                'checkpoint_sha256': result['place_sha256'],
                'snapshot': result['reset']['source'],
                'target_source': result.get('vision_tray_target_source'),
                'failure': result.get('failure') or '',
            })
        page = OUTPUT / f'trial_{trial:02d}.html'
        page.write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8">
<title>Scissor Place trial {trial:02d}</title><style>
body{{font:16px Arial,sans-serif;color:#142535;background:white;margin:26px}}
a{{color:#145789}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}
section{{min-width:0}}img{{width:100%;height:auto;border:1px solid #d4dce2}}
small{{color:#516270}}
</style><p><a href="INDEX.html">All 10 paired trials</a></p>
<h1>Scissor Place · held-out trial {trial:02d}</h1>
<p>Same saved test start and camera-selected tray target. Each GIF spans the complete Place skill, sampled every five 20 ms simulation steps.</p>
<div class="grid"><section><h2>Old checkpoint · {('SUCCESS' if 'SUCCESS' in pair['old'] else 'FAIL')}</h2>
<img src="{html.escape(pair['old'])}" alt="Old Place policy rollout"></section>
<section><h2>New checkpoint · {('SUCCESS' if 'SUCCESS' in pair['new'] else 'FAIL')}</h2>
<img src="{html.escape(pair['new'])}" alt="New Place policy rollout"></section></div>
<p><small>Place only: robot starts holding the Scissor. The GIFs show Front, Top, and Tray cameras. Time labels are simulation time.</small></p></html>''')
    with (OUTPUT / 'manifest.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT / 'manifest.json').write_text(json.dumps(rows, indent=2) + '\n')
    links = '\n'.join(
        f'<tr><td><a href="trial_{i:02d}.html">{i:02d}</a></td>'
        + ''.join(
            f'<td><a href="{html.escape(next(r["gif"] for r in rows if r["trial"] == i and r["model"] == m))}">'
            f'{next(r["outcome"] for r in rows if r["trial"] == i and r["model"] == m)}</a></td>'
            for m in ('old', 'new')) + '</tr>' for i in range(1, 11))
    (OUTPUT / 'INDEX.html').write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8">
<title>All Scissor Place episodes</title><style>
body{{font:17px Arial,sans-serif;color:#142535;background:white;max-width:920px;margin:36px auto}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #cbd4da;padding:12px;text-align:left}}
a{{color:#145789}}
</style><h1>Scissor Place: 10 paired held-out trials</h1>
<p>New checkpoint: <strong>7/10 successful</strong>. Old checkpoint: <strong>3/10 successful</strong>.</p>
<p>Open a trial number to compare the complete Place-skill GIFs side by side. The robot starts holding the Scissor; these are not full Pick-to-Place episodes. Front, Top, and Tray views are shown every five simulation steps (approximately 0.1 s). Time in the GIF is simulation time. Both policies use the same saved test start and live camera-selected target for each numbered trial.</p>
<table><tr><th>Trial</th><th>Old policy GIF</th><th>New policy GIF</th></tr>{links}</table>
<p><a href="manifest.csv">Download episode manifest CSV</a> · <a href="../RESULTS.md">Detailed results</a></p></html>''')
    (OUTPUT / 'README.txt').write_text(
        'All 20 complete Scissor Place skill episodes are in this folder.\n'
        'Open INDEX.html to select trial 01–10 and compare old/new side by side.\n'
        'The GIFs sample every five 20 ms simulation steps, from the first Place action\n'
        'through physical success or the 400-step timeout. Every recorded action remains\n'
        'in the original trial folder actions.jsonl. These are Place-only episodes:\n'
        'the robot starts with a held Scissor; Pick is not included.\n'
        'New Place: 7/10 success. Old Place: 3/10 success on the same ten starts.\n'
    )
    print(f'{len(rows)} verified full-skill GIFs packaged in {OUTPUT}')


if __name__ == '__main__':
    main()
