"""Check split, target, and stage contracts for the new Scissor Place corpus."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np


def main(root: Path) -> None:
    expected = {'train': (65, 80), 'valid': (15, 25), 'test': (8, 15)}
    report = {'contract': 'scissor_free_place_v2', 'splits': {}}
    coordinates = {}
    all_scenes = {}
    total = 0
    for split, (minimum, maximum) in expected.items():
        files = sorted((root / split / 'place_policy/scissor').glob('episode_*.h5'))
        count = len(files)
        if not minimum <= count <= maximum:
            raise ValueError(f'{split}: expected {minimum}..{maximum}, found {count}')
        total += count
        goals, scenes, lanes = [], set(), set()
        for path in files:
            with h5py.File(path) as f:
                if f.attrs['dataset_split'] != split or f.attrs['target_object'] != 'scissor':
                    raise ValueError(f'Split or instrument mismatch: {path}')
                if f.attrs['tray_contract'] != 'scissor_free_place_v2':
                    raise ValueError(f'Old fixed-target record mixed in: {path}')
                names = [x.decode() if isinstance(x, bytes) else str(x) for x in f['stage_names'][:]]
                if not names[0].endswith('MOVE_TO_TARGET') or not names[-1].endswith('RETREAT'):
                    raise ValueError(f'Incomplete Place skill window: {path}')
                slot = f['debug_gt/target_slot_b'][0]
                if slot.shape != (3,) or not np.isfinite(slot).all():
                    raise ValueError(f'Invalid Place target: {path}')
                goals.append(tuple(np.round(slot[:2], 3)))
                target = json.loads(f.attrs['tray_slot_target'])
                lanes.add(target['destination_lane'])
                scene = (str(f.attrs['spawn_requested_all']),
                         str(f.attrs['initial_tray_occupancy']),
                         tuple(np.round(slot, 4)))
                if scene in scenes:
                    raise ValueError(f'Duplicate scene key inside {split}: {scene}')
                scenes.add(scene)
                if scene in all_scenes:
                    raise ValueError(f'Scene shared by {all_scenes[scene]} and {split}: {path}')
                all_scenes[scene] = split
        coordinates[split] = set(goals)
        report['splits'][split] = {'episodes': count, 'unique_goals_1mm': len(coordinates[split]),
                                   'destination_lanes': sorted(lanes)}
    if len(coordinates['train']) < 10:
        raise ValueError('Fewer than ten distinct training goals')
    if total != 100:
        raise ValueError(f'Expected 100 committed episodes, found {total}')
    # Equal coordinates at 1 mm may occur across splits; independent scenes are
    # defined by separately recorded trajectories and randomized layouts.
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
