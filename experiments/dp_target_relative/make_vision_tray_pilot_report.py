"""Create readable local evidence from the camera-selected Place pilot."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = '/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf'
BOLD = '/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    folder = args.folder
    summary = json.loads((folder/'summary.json').read_text())
    rows = [r for r in summary['trials'] if r['complete']]
    with (folder/'trial_table.csv').open('w', newline='') as out:
        names = ('trial','instrument','condition','success','failure','occupancy_exact',
                 'selected_lane_gt_empty','expected_occupied_lanes','observed_occupied',
                 'selected_lane','target_differs_from_historical_lane','selection_strategy',
                 'model_action_steps','gif','overlay')
        writer = csv.DictWriter(out, fieldnames=names)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in names})
    lines = ['# Camera-selected Place pilot', '',
             'Local Place skill from held-out test starts. The object is already held. '
             'RF-DETR B and live tray RGB-D determine occupancy; the trained specialist DP supplies every Place action.',
             '', f'Completed: **{summary["completed"]}/{summary["planned"]}**; '
             f'Place success: **{summary["successes"]}/{summary["completed"]}**; '
             f'exact occupancy: **{summary["occupancy_exact"]}/{summary["completed"]}**; '
             f'camera-selected target truly empty: **{summary["selected_lane_gt_empty"]}/{summary["completed"]}**.',
             '', f'Selected target differed from the historical class lane in '
             f'**{summary.get("changed_target_trials", 0)}/{summary["completed"]}** trials; '
             f'Place succeeded in **{summary.get("changed_target_successes", 0)}/{summary.get("changed_target_trials", 0)}** of those.',
             '', '| Tool | Tray condition | Place | Occupancy | Selected lane | DP actions |',
             '|---|---|---|---|---:|---:|']
    for r in rows:
        lines.append(f'| {r["instrument"]} | {r["condition"]} | '
                     f'{"success" if r["success"] else "failure: " + str(r["failure"])} | '
                     f'{"exact" if r["occupancy_exact"] else "mismatch"} | '
                     f'{r["selected_lane"]} | {r["model_action_steps"]} |')
    selection = rows[0].get('selection_strategy') if rows else 'unknown'
    if selection == 'center_free':
        selection_text = ('This counterfactual selector chooses the most central visibly free lane, '
                          'without using tool class or measured TCP. It tests whether the existing '
                          'policy can transfer to a different lane; it is not a new trained policy.')
    else:
        selection_text = ('The selector chooses the visible free lane nearest the measured TCP. '
                          'These prepared starts are near the historical target lane.')
    lines += ['', 'The five lane footprints and tray floor are calibrated beforehand. '
              'Their **occupancy is inferred from camera predictions**. '+selection_text+' '
              'This pilot does not prove arbitrary free-space placement.',
              '', 'Simulator object state is used to reset the held-out start and score physical placement; '
              'it is not supplied to the camera selector or DP as a target. '
              'These correlated test starts are a feasibility pilot, not a replacement for '
              'the historical 100-trial known-slot Place benchmark.',
              '', 'Open `GIF_INDEX.html` for full rollout GIFs. Each trial folder contains '
              '`live_tray_sensor.npz`, `vision_tray_target.png`, `vision_tray_target.json`, '
              '`actions.jsonl`, `events.jsonl`, `result.json`, and its GIF.']
    (folder/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    if rows:
        cols = 5
        tile_w, tile_h = 462, 512
        canvas = Image.new('RGB',(cols*tile_w, 2*tile_h+60),'white')
        draw = ImageDraw.Draw(canvas)
        title = ImageFont.truetype(BOLD, 25)
        small = ImageFont.truetype(FONT, 20)
        draw.text((16,8),'Live tray camera: selected free lane (yellow), detected occupied lanes (red)',font=title,fill='#1a2b38')
        for i,row in enumerate(rows):
            path = Path(row['overlay'])
            if not path.exists():
                continue
            x, y = (i%cols)*tile_w, (i//cols)*tile_h+55
            image = Image.open(path).convert('RGB')
            canvas.paste(image,(x+7,y+7))
            color = '#087c52' if row['success'] else '#b3332c'
            draw.text((x+8,y+458),f'{row["instrument"]} | {row["condition"]}',font=small,fill='#1a2b38')
            draw.text((x+8,y+480),'SUCCESS' if row['success'] else 'FAIL',font=small,fill=color)
        canvas.save(folder/'tray_targets_contact_sheet.png')
    print(folder/'RESULTS.md')


if __name__ == '__main__':
    main()
