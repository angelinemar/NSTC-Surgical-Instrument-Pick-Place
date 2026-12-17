"""Resumable paired Scissor Place evaluation on ten held-out new H5 starts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from workspace_root import workspace_root

ROOT = workspace_root()
REPO = Path(__file__).resolve().parents[2]
ISAAC = Path(os.environ.get('NSTC_ISAAC_PYTHON',ROOT / '.venv-isaacsim6/bin/python'))
PICK = REPO / 'models/dp/target_relative/target_relative_dp_scissor_v1_20261103/checkpoint_best.pt'
OLD = REPO / 'models/dp/target_relative/target_relative_dp_scissor_place_v1_20261103/checkpoint_best.pt'
DATA = ROOT / 'datasets/DP datasets/NSTC/DP_scissor_free_place_v2'


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--new-place', type=Path, required=True)
    p.add_argument('--output', type=Path, default=ROOT/'datasets/DP_evaluation/scissor_free_place_v2_paired')
    p.add_argument('--limit', type=int, default=10)
    a = p.parse_args()
    if not 1 <= a.limit <= 10:
        p.error('--limit must be 1..10')
    snapshots = sorted((DATA/'test/place_policy/scissor').glob('episode_*.h5'))
    if len(snapshots) != 10:
        raise RuntimeError(f'Expected ten held-out test snapshots, found {len(snapshots)}')
    hashes = {name:digest(path) for name,path in [('pick',PICK),('old_place',OLD),('new_place',a.new_place)]}
    a.output.mkdir(parents=True,exist_ok=True)
    plan = {'contract':'scissor_free_place_paired_v1','target_source':'live_tray_rgbd_rfdetr_b',
            'snapshots':[str(x) for x in snapshots], 'checkpoint_sha256':hashes,
            'success_gate':'physical settled Scissor at camera-selected target'}
    plan_file = a.output/'plan.json'
    if plan_file.exists() and json.loads(plan_file.read_text()) != plan:
        raise RuntimeError('Frozen plan or checkpoint hash changed; choose a new output directory')
    plan_file.write_text(json.dumps(plan,indent=2)+'\n')
    env = os.environ.copy()
    env['OMNI_KIT_ACCEPT_EULA']='yes'
    env['NSTC_WORKSPACE_ROOT']=str(ROOT)
    env['NSTC_REPO_ROOT']=str(REPO)
    env['PYTHONPATH']=':'.join([str(REPO),str(REPO/'experiments'),str(ROOT/'versions/6.0'),str(ROOT/'versions/6.0/compat')])
    all_rows = []
    # Evaluate the new policy first so its held-out rate is available promptly.
    # Existing trial folders remain resumable independently of this order.
    for model, place in [('new',a.new_place),('old',OLD)]:
        for i,snapshot in enumerate(snapshots[:a.limit]):
            folder=a.output/model/f'trial_{i+1:02d}'
            result=folder/'result.json'
            if not result.exists():
                if folder.exists():
                    retry=1
                    while folder.with_name(folder.name+f'_incomplete_{retry}').exists():
                        retry+=1
                    shutil.move(str(folder),str(folder.with_name(folder.name+f'_incomplete_{retry}')))
                folder.parent.mkdir(parents=True,exist_ok=True)
                cmd=[str(ISAAC),str(REPO/'evaluation/dp_trial.py'),
                     '--snapshot',str(snapshot),'--snapshot-split','test','--skill','place',
                     '--pick',str(PICK),'--place',str(place),'--object','scissor',
                     '--mode','grid','--seed',str(20261129+i),'--output',str(folder),
                     '--max-steps','400','--vision-tray-target',
                     '--tray-target-source','observed_free_space','--headless']
                log=folder.parent/f'trial_{i+1:02d}.log'
                with log.open('w') as handle:
                    subprocess.run(cmd,cwd=ROOT/'versions/6.0',env=env,stdout=handle,
                                   stderr=subprocess.STDOUT,check=True)
            row=json.loads(result.read_text())
            if row.get('place_checkpoint')!=str(place) or row.get('place_sha256')!=hashes[f'{model}_place']:
                raise RuntimeError(f'Checkpoint provenance mismatch in {result}')
            row={'model':model,'trial':i+1,'snapshot':str(snapshot),
                 'success':bool(row.get('place_success')),'failure':row.get('failure'),
                 'gif':row.get('gif'),'vision_target_slot_b':row.get('vision_target_slot_b'),
                 'trial_complete':bool(row.get('trial_complete'))}
            all_rows.append(row)
            (a.output/'results.json').write_text(json.dumps(all_rows,indent=2)+'\n')
            done=[r for r in all_rows if r['model']==model]
            print(f'{model} {i+1}/{a.limit}: {"SUCCESS" if row["success"] else "FAIL"}; '
                  f'cumulative {sum(r["success"] for r in done)}/{len(done)}',flush=True)
    summary={m:{'successes':sum(r['success'] for r in all_rows if r['model']==m),
                'attempts':sum(r['model']==m for r in all_rows)} for m in ('old','new')}
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
