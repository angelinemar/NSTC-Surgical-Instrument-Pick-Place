"""One entry point for every P4 object recorder, with output-safety preflight."""

from __future__ import annotations

import argparse
import os

from object_handlers import HANDLERS, get_handler
from runner import run_handler


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--object", choices=tuple(HANDLERS))
    parser.add_argument("--list-objects", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument('--camera-size', type=int, choices=(224, 448), default=448,
                        help='Recorded square RGB size. Native sensor, wider table view, no crop. 448 retains more detail.')
    parser.add_argument('--randomization', choices=('off', 'train'), default='train')
    parser.add_argument('--randomization-seed', type=int, default=17)
    parser.add_argument('--distractor-min', type=int, default=12)
    parser.add_argument('--distractor-max', type=int, default=18)
    parser.add_argument('--scene-audit-only', action='store_true',help='Settle and save six-camera label preview, then exit without recording demonstrations.')
    parser.add_argument('--dataset-purpose', choices=('detection','dp','both'), default='detection')
    parser.add_argument('--dataset-split', choices=('auto','train','valid','test','unassigned'), default='auto')
    parser.add_argument('--shutdown-mode', choices=('native','verified-exit'),
                        default=os.environ.get('P4_SHUTDOWN_MODE', 'verified-exit' if os.name=='nt' else 'native'))
    parser.add_argument('--session-config',help='Control-panel session JSON')
    parser.add_argument('--tray-occupancy',choices=['random','empty','full','manual'],default='random',
                        help='Initial tray occupancy. Random holds 0-3 other classes so at least one non-target remains on the table; full holds all four. Target slot is always empty.')
    parser.add_argument('--scissor-free-place',action='store_true',
                        help='New Scissor Place dataset: vary the free tray target and save MOVE_TO_TARGET through RETREAT. Use a fresh output folder.')
    parser.add_argument("--max-attempts", type=int, default=None,
                        help="Stop with nonzero exit after this many attempts; 0 = unlimited")
    known, forwarded = parser.parse_known_args()
    # Dataset capture is locked to the validated native-resolution mode.  This
    # is a renderer-wide setting, so it applies uniformly to all six cameras.
    # Diagnostic utilities may still compare other modes without going through
    # the recorder entry point.
    os.environ['P4_ANTIALIASING_MODE'] = 'DLAA'
    os.environ['P4_CAMERA_SIZE'] = str(known.camera_size)
    if not 4 <= known.distractor_min <= known.distractor_max <= 30:
        parser.error('Distractor range must satisfy 4 <= min <= max <= 30')
    os.environ['P4_DISTRACTOR_MIN'] = str(known.distractor_min)
    os.environ['P4_DISTRACTOR_MAX'] = str(known.distractor_max)
    os.environ['P4_SCENE_AUDIT_ONLY'] = '1' if known.scene_audit_only else '0'
    os.environ['P4_RANDOMIZATION'] = known.randomization
    os.environ['P4_RANDOMIZATION_SEED'] = str(known.randomization_seed)
    os.environ['P4_DATASET_PURPOSE'] = known.dataset_purpose
    os.environ['P4_DATASET_SPLIT'] = known.dataset_split
    os.environ['P4_SHUTDOWN_MODE'] = known.shutdown_mode
    if any(a.startswith('--center_crop_size') for a in forwarded):
        parser.error('P4 uses native square images; --center_crop_size is no longer supported')
    forwarded.extend(['--center_crop_size', '0'])
    os.environ['P4_TRAY_OCCUPANCY']=known.tray_occupancy
    os.environ['P4_SCISSOR_FREE_PLACE']='1' if known.scissor_free_place else '0'
    if known.session_config:
        from pathlib import Path
        os.environ['P4_SESSION_CONFIG'] = str(Path(known.session_config).resolve())
    if known.max_attempts is not None:
        if known.max_attempts < 0:
            parser.error('--max-attempts must be nonnegative')
        os.environ['P4_MAX_ATTEMPTS'] = str(known.max_attempts)
    if known.list_objects:
        for name, handler in HANDLERS.items():
            print(f"{name:16s} id={handler.object_type_id} backend={handler.backend}")
        return
    if not known.object:
        parser.error("--object is required unless --list-objects is used")
    # A recorder always needs actual sensor rendering, including headless.
    if '--enable_cameras' not in forwarded:
        forwarded.append('--enable_cameras')
    if known.dry_run:
        from runner import _validate_files
        handler = get_handler(known.object)
        backend = _validate_files(handler)
        print("DRY_RUN_OK object=", handler.name)
        print("backend=", backend)
        return
    # Validate before run_handler writes a new scene manifest into this folder.
    from pathlib import Path
    from phase4_feedback import completed_episode_count
    output_parser = argparse.ArgumentParser(add_help=False)
    output_parser.add_argument('--out_dir',default='datasets/phase3_grid_split')
    output_parser.add_argument('--resume',action='store_true')
    output_parser.add_argument('--record_mode',default='both',choices=['both','pick','place'])
    output, _ = output_parser.parse_known_args(forwarded)
    if known.scissor_free_place and (known.object!='scissor' or output.record_mode!='place' or known.dataset_split not in ('auto','test')):
        parser.error('--scissor-free-place requires --object scissor --record_mode place --dataset-split auto or test')
    marker=Path(output.out_dir).resolve()/'scissor_free_place_contract.json'
    if output.resume and marker.exists()!=known.scissor_free_place:
        parser.error('Resume Place target contract differs from the output folder')
    os.environ.pop('P4_RESUME_CAMERA_MANIFEST', None)
    if output.resume:
        manifest = Path(output.out_dir).resolve()/'scene_manifest.json'
        if not manifest.is_file():
            parser.error('Resume requires the original scene_manifest.json to preserve camera calibration')
        os.environ['P4_RESUME_CAMERA_MANIFEST'] = str(manifest)
    from src.recorder.episode_split import episode_files
    existing = episode_files(output.out_dir,'pick') + episode_files(output.out_dir,'place')
    if output.resume:
        import json
        contract_path = Path(output.out_dir) / 'capture_contract.json'
        if contract_path.exists():
            original_contract = json.loads(contract_path.read_text())
            os.environ['P4_DATASET_SPLIT'] = original_contract['split']
            os.environ['P4_RANDOMIZATION_SEED'] = str(original_contract['session_seed'])
    if existing and not output.resume:
        parser.error('Output already contains episodes; use --resume or a fresh --out_dir')
    if output.resume:
        completed_episode_count(output.out_dir,known.object,output.record_mode)
    if known.scissor_free_place and not output.resume:
        marker.parent.mkdir(parents=True,exist_ok=True)
        import json
        marker.write_text(json.dumps(dict(contract='scissor_free_place_v2',
                                          dataset_split=known.dataset_split,
                                          evaluation_only=known.dataset_split=='test',
                                          target='expert-randomized continuous free tray region',
                                          policy_window='MOVE_TO_TARGET..RETREAT',
                                          inference_target='live tray RGB-D + RF-DETR B'),indent=2)+'\n')
    run_handler(get_handler(known.object), forwarded)


if __name__ == "__main__":
    main()
