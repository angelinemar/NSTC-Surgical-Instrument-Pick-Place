"""Capture live tray RGB-D for calibrated-lane or observed-free-space Place targets."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np


def capture_and_estimate(env, ns, evidence, output: Path, read_live_sensors,
                         selection='nearest_tcp', source='calibrated_lanes', instrument=None):
    import torch
    camera = env.scene['cam_tray']

    def to_base(position_w):
        position = torch.as_tensor(position_w, dtype=torch.float32, device=env.device)
        return ns['to_base_pos'](env, position).detach().cpu().numpy().astype(np.float32)

    sensor = output / 'live_tray_sensor.npz'
    data=dict(
        rgb=camera.data.output['rgb'][0].detach().cpu().numpy()[..., :3].astype(np.uint8),
        depth=camera.data.output['distance_to_image_plane'][0].detach().cpu().numpy().squeeze().astype(np.float32),
        intrinsics=camera.data.intrinsic_matrices[0].detach().cpu().numpy().astype(np.float32),
        position_b=to_base(camera.data.pos_w[0]),
        quaternion_b_ros=ns['to_base_quat'](env, camera.data.quat_w_ros[0]).detach().cpu().numpy().astype(np.float32),
        ee_position_b=read_live_sensors(env, image_size=448)['robot_proprio'][9:12].astype(np.float32))
    if source == 'calibrated_lanes':
        from phase4_tray_slots import ORDER, axes, slot_spec
        from phase4_scene import LAYOUT
        down, right = axes(LAYOUT)
        centers, corners = [], []
        for name in ORDER:
            slot = slot_spec(name, LAYOUT)
            center = np.asarray([*slot['center_xy'], float(evidence.tray_z)], dtype=float)
            length_half, width_half = np.asarray(slot['size_local_xy']) / 2
            vertices = [center-down*length_half-right*width_half,
                        center-down*length_half+right*width_half,
                        center+down*length_half+right*width_half,
                        center+down*length_half-right*width_half]
            centers.append(to_base(center))
            corners.append([to_base(vertex) for vertex in vertices])
        data.update(slot_centers_b=np.asarray(centers, dtype=np.float32),
                    slot_corners_b=np.asarray(corners, dtype=np.float32),
                    floor_z_b=np.float32(centers[0][2]))
    elif source != 'observed_free_space':
        raise ValueError(f'Unknown tray target source: {source}')
    np.savez_compressed(sensor, **data)
    result = output / 'vision_tray_target.json'
    workspace = Path(os.environ.get('NSTC_WORKSPACE_ROOT',Path(__file__).resolve().parents[3]))
    repo = Path(os.environ.get('NSTC_REPO_ROOT',workspace/'NSTC-Surgical-Instrument-Pick-Place'))
    command = [str(Path(os.environ.get('NSTC_RFDETR_PYTHON',repo/'.venv-rfdetr/bin/python')))]
    if source == 'observed_free_space':
        if not instrument:
            raise ValueError('Instrument footprint required for visual free-space planning')
        command += [str(repo/'experiments/dp_target_relative/estimate_tray_free_space.py'),
                    '--sensor-npz', str(sensor), '--output', str(result),
                    '--instrument', instrument]
    else:
        command += [str(repo/'experiments/dp_target_relative/estimate_tray_empty_slot.py'),
                    '--sensor-npz', str(sensor), '--output', str(result),
                    '--selection', selection]
    with (output/'tray_estimator.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.loads(result.read_text())
