"""Run a small, resumable five-class camera-selected Place pilot."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import h5py

from benchmark_joint_vs_individual import ROOT, checkpoints


NAMES = ('scalpel', 'scissor', 'love_retractor', 'kelly', 'scalpel_type2')
DEFAULT_OUT = ROOT/'datasets/DP_evaluation/vision_tray_place_pilot/five_class_test_v1'


def plan_cases():
    cases = []
    for name in NAMES:
        directory = ROOT/f'datasets/DP datasets/NSTC/DP datasets/{name}/{name}/test/place_policy/{name}'
        options = []
        for path in sorted(directory.glob('episode_*.h5')):
            with h5py.File(path) as h:
                if h.attrs['dataset_split'] != 'test' or h.attrs['policy_skill'] != 'place':
                    continue
                occupied = json.loads(h.attrs['initial_tray_objects'])
            options.append((len(occupied), path, occupied))
        if not options:
            raise RuntimeError(f'No held-out Place episodes for {name}')
        for tag, choice in (('least_clutter', min(options, key=lambda x:(x[0],str(x[1])))),
                            ('most_clutter', max(options, key=lambda x:(x[0],str(x[1]))))):
            if tag == 'most_clutter' and str(choice[1].resolve()) == cases[-1]['snapshot']:
                remaining = [x for x in options if x[1] != choice[1]]
                if remaining:
                    choice = max(remaining, key=lambda x:(x[0],str(x[1])))
            cases.append(dict(instrument=name, condition=tag, snapshot=str(choice[1].resolve()),
                              expected_occupied=choice[2]))
    return cases


def summarize(output, cases):
    rows = []
    for index, case in enumerate(cases, 1):
        path = output/f'trial_{index:02d}_{case["instrument"]}_{case["condition"]}'
        result_file = path/'result.json'
        if not result_file.exists():
            rows.append(dict(**case, trial=index, complete=False))
            continue
        result = json.loads(result_file.read_text())
        choice_file = path/'vision_tray_target.json'
        choice = json.loads(choice_file.read_text()) if choice_file.exists() else None
        observed = choice['occupied_lanes'] if choice else None
        expected = sorted(NAMES.index(name) for name in case['expected_occupied'])
        selected = choice['selected_lane'] if choice else None
        actions_file = path/'actions.jsonl'
        rows.append(dict(**case, trial=index, complete=True,
                         success=bool(result.get('place_success')), failure=result.get('failure'),
                         technical_invalid='RESET_INVALID' in str(result.get('failure','')),
                         checkpoint=result.get('place_checkpoint'),
                         protocol=result.get('protocol'), model_inference_used=result.get('model_inference_used'),
                         oracle_object_pose_used=result.get('oracle_object_pose_used'),
                         observed_occupied=observed, expected_occupied_lanes=expected,
                         occupancy_exact=(observed == expected) if observed is not None else None,
                         selected_lane=selected,
                         target_differs_from_historical_lane=(selected != NAMES.index(case['instrument'])) if selected is not None else None,
                         selection_strategy=choice.get('selection_strategy') if choice else None,
                         selected_lane_gt_empty=(selected not in expected) if selected is not None else None,
                         model_action_steps=sum(1 for _ in actions_file.open()) if actions_file.exists() else 0,
                         gif=result.get('gif'), overlay=str(choice_file.with_suffix('.png')) if choice else None,
                         result_file=str(result_file)))
    completed = [r for r in rows if r['complete']]
    report = dict(contract='vision_tray_place_five_class_pilot_v1', planned=len(cases),
                  completed=len(completed), successes=sum(r['success'] for r in completed),
                  occupancy_exact=sum(r['occupancy_exact'] is True for r in completed),
                  selected_lane_gt_empty=sum(r['selected_lane_gt_empty'] is True for r in completed),
                  changed_target_trials=sum(r['target_differs_from_historical_lane'] is True for r in completed),
                  changed_target_successes=sum(r['success'] and r['target_differs_from_historical_lane'] is True for r in completed),
                  caveat='Two selected test starts per class; not a 100-trial benchmark or a complete Pick-to-Place cycle.',
                  trials=rows)
    (output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=DEFAULT_OUT)
    p.add_argument('--selection', choices=('nearest_tcp', 'center_free'), default='nearest_tcp')
    p.add_argument('--least-only', action='store_true', help='Use one least-clutter test start per class')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    cases = plan_cases()
    if a.least_only:
        cases = [case for case in cases if case['condition'] == 'least_clutter']
    plan = a.output/'plan.json'
    if plan.exists() and json.loads(plan.read_text()) != cases:
        raise RuntimeError('Frozen pilot plan changed')
    plan.write_text(json.dumps(cases, indent=2)+'\n')
    env = os.environ.copy()
    env['OMNI_KIT_ACCEPT_EULA'] = 'yes'
    env['PYTHONPATH'] = ':'.join(map(str,(ROOT/'experiments',ROOT/'versions/6.0',ROOT/'versions/6.0/compat')))
    for index, case in enumerate(cases, 1):
        run = a.output/f'trial_{index:02d}_{case["instrument"]}_{case["condition"]}'
        if (run/'result.json').exists():
            print(f'{index:02d}/{len(cases)} {case["instrument"]} {case["condition"]}: already complete', flush=True)
            continue
        pick, place = checkpoints('individual',case['instrument'])
        cmd = [str(ROOT/'.venv-isaacsim6/bin/python'),'-m','evaluation.dp_trial',
               '--snapshot',case['snapshot'],'--snapshot-split','test','--skill','place',
               '--object',case['instrument'],'--mode','grid','--seed',str(20261126+index),
               '--max-steps','300','--headless','--vision-tray-target',
               '--tray-selection',a.selection,
               '--pick',str(pick),'--place',str(place),'--output',str(run)]
        with (a.output/f'trial_{index:02d}.log').open('w') as log:
            code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        report = summarize(a.output,cases)
        row = report['trials'][index-1]
        print(f'{index:02d}/{len(cases)} {case["instrument"]} {case["condition"]}: '
              f'{"SUCCESS" if row.get("success") else "FAIL"} '
              f'occupancy_exact={row.get("occupancy_exact")} '
              f'free_target={row.get("selected_lane_gt_empty")} '
              f'actions={row.get("model_action_steps")} exit={code}', flush=True)
    report = summarize(a.output,cases)
    print(json.dumps({k:report[k] for k in ('planned','completed','successes','occupancy_exact','selected_lane_gt_empty')},indent=2),flush=True)


if __name__ == '__main__':
    main()
