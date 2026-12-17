"""Audit every held-out DP Place scene with the continuous visual tray planner.

Ground-truth masks and tray metadata are used only after prediction for scoring.
This is a perception/target test, not a robot Place success benchmark.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from workspace_root import workspace_root

import cv2
import h5py
import numpy as np

from estimate_tray_free_space import infer,overlay

ROOT=workspace_root()
SOURCE=ROOT/'datasets/DP datasets/NSTC/DP datasets'
OUT=ROOT/'datasets/DP_evaluation/vision_tray_place_pilot/continuous_visual_target_test50_v1'
NAMES=('scalpel','scissor','love_retractor','kelly','scalpel_type2')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    from instrument_bridge.api import InstrumentDetector
    detector=InstrumentDetector(model='B',threshold=.1)
    rows=[]
    for name in NAMES:
        files=sorted((SOURCE/name/name/'test/place_policy'/name).glob('episode_*.h5'))
        if len(files)!=10:raise RuntimeError(f'Expected 10 held-out Place scenes for {name}')
        for path in files:
            with h5py.File(path) as f:
                rgb=f['observations/cam_tray_rgb'][0]
                depth=f['observations/cam_tray_depth'][0].astype(np.float32)
                k=f['camera_calibration/cam_tray/intrinsics_output'][0]
                pos=f['camera_calibration/cam_tray/position_b'][0]
                quat=f['camera_calibration/cam_tray/quaternion_b_ros'][0]
                ee=f['observations/robot_proprio'][0,9:12]
                gt_instance=f['observations/cam_tray_instance'][0]
                gt_occupied=set(json.loads(f.attrs['initial_tray_objects']))
                id_to_name={int(key):value['name'] for key,value in json.loads(f.attrs['instance_classes']).items()}
            folder=OUT/name/path.stem
            folder.mkdir(parents=True,exist_ok=True)
            try:
                result,inner,poly=infer(rgb,depth,k,pos,quat,ee,name,detector)
                result['source_episode']=str(path)
                result['ground_truth_occupied_for_scoring']=sorted(gt_occupied)
                result['predicted_on_tray_classes']=sorted({d['class_name'] for d in result['detections'] if d['on_tray']})
                result['occupancy_exact']=set(result['predicted_on_tray_classes'])==gt_occupied
                if poly is not None:
                    candidate=np.zeros(gt_instance.shape,np.uint8)
                    cv2.fillConvexPoly(candidate,np.round(poly).astype(np.int32),1)
                    gt_ids=[key for key,value in id_to_name.items() if value in gt_occupied]
                    gt_mask=np.isin(gt_instance,gt_ids)
                    overlap=int(np.count_nonzero(candidate & gt_mask))
                    result['gt_visible_mask_overlap_px']=overlap
                    result['gt_visible_mask_clear']=overlap==0
                else:
                    result['gt_visible_mask_overlap_px']=None
                    result['gt_visible_mask_clear']=None
                overlay(rgb,inner,poly,result,folder/'overlay.png')
                status=result['status']
            except Exception as exc:
                result=dict(status='error',error=type(exc).__name__+': '+str(exc),source_episode=str(path),
                            ground_truth_occupied_for_scoring=sorted(gt_occupied))
                status='error'
            (folder/'target.json').write_text(json.dumps(result,indent=2)+'\n')
            row=dict(instrument=name,episode=path.stem,gt_occupied_count=len(gt_occupied),
                     status=status,occupancy_exact=result.get('occupancy_exact'),
                     target_b=result.get('target_b'),candidate_count=result.get('candidate_count'),
                     gt_visible_mask_clear=result.get('gt_visible_mask_clear'),
                     gt_visible_mask_overlap_px=result.get('gt_visible_mask_overlap_px'),
                     error=result.get('error'),detail=str(folder/'target.json'),overlay=str(folder/'overlay.png'))
            rows.append(row)
            print(f'{len(rows):02d}/50 {name} {path.stem}: {status} '
                  f'occupancy_exact={row["occupancy_exact"]} '
                  f'gt_visible_clear={row["gt_visible_mask_clear"]}',flush=True)
    with (OUT/'cases.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    summary=dict(contract='continuous_visual_tray_target_test50_v1',tested=len(rows),
                 target_selected=sum(r['status']=='target_selected' for r in rows),
                 occupancy_exact=sum(r['occupancy_exact'] is True for r in rows),
                 selected_footprint_clear_of_visible_gt_masks=sum(r['gt_visible_mask_clear'] is True for r in rows),
                 errors=sum(r['status']=='error' for r in rows),
                 by_occupancy={str(k):[r for r in rows if r['gt_occupied_count']==k] for k in range(5)},
                 note='Perception/target test only; no trained DP actions or physical placement outcome measured.',
                 cases=rows)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({key:summary[key] for key in ('tested','target_selected','occupancy_exact',
                                                  'selected_footprint_clear_of_visible_gt_masks','errors')},indent=2))


if __name__=='__main__':main()
