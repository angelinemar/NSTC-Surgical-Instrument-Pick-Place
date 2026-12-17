"""Choose a visibly empty calibrated tray lane from live tray RGB-D.

Only RGB-D, camera calibration, a fixed tray-lane calibration, and measured TCP
are inputs. Simulator object occupancy and assigned target class are not read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation


NAMES = ('scalpel', 'scissor', 'love_retractor', 'kelly', 'scalpel_type2')
from workspace_root import workspace_root

ROOT = workspace_root()


def rotation_wxyz(q):
    return Rotation.from_quat([q[1], q[2], q[3], q[0]])


def project(points_b, k, position_b, quat_b_ros):
    camera = rotation_wxyz(quat_b_ros).inv().apply(points_b-position_b)
    if np.any(camera[:, 2] <= 0):
        raise ValueError('Tray calibration is behind camera')
    return np.stack((k[0, 0]*camera[:, 0]/camera[:, 2]+k[0, 2],
                     k[1, 1]*camera[:, 1]/camera[:, 2]+k[1, 2]), axis=1)


def mask_points_b(mask, depth, k, position_b, quat_b_ros):
    v, u = np.where(mask & np.isfinite(depth) & (depth > 0))
    if len(u) < 12:
        return np.empty((0, 3), dtype=float)
    z = depth[v, u]
    points_camera = np.stack(((u-k[0, 2])*z/k[0, 0],
                              (v-k[1, 2])*z/k[1, 1], z), axis=1)
    return rotation_wxyz(quat_b_ros).apply(points_camera)+position_b


def infer(rgb, depth, k, position_b, quat_b_ros, centers_b, corners_b,
          floor_z_b, ee_position_b, detector, selection='nearest_tcp'):
    if rgb.shape[:2] != depth.shape or centers_b.shape != (5, 3) or corners_b.shape != (5, 4, 3):
        raise ValueError('Unexpected tray sensor or lane calibration shape')
    if not np.isfinite(centers_b).all() or not np.isfinite(corners_b).all():
        raise ValueError('Nonfinite tray calibration')
    uv = [project(poly, k, position_b, quat_b_ros) for poly in corners_b]
    for poly in uv:
        if (poly[:, 0].max() < 0 or poly[:, 0].min() >= rgb.shape[1] or
                poly[:, 1].max() < 0 or poly[:, 1].min() >= rgb.shape[0]):
            raise ValueError('Calibrated tray lane is outside camera image')
    detections, masks = detector.predict(rgb, include_masks=False)
    occupied = set()
    objects = []
    # Use depth to reject the held instrument high above the tray. Only
    # detections near the tray support can occupy a destination lane.
    for obj, mask in zip(detections['objects'], masks):
        points = mask_points_b(mask, depth, k, position_b, quat_b_ros)
        record = {k: obj[k] for k in ('class_name', 'score', 'bbox_xyxy', 'mask_area_px')}
        record['valid_depth_points'] = len(points)
        if len(points):
            median = np.median(points, axis=0)
            record['median_position_b'] = median.tolist()
            height = float(median[2]-floor_z_b)
            record['height_above_tray_m'] = height
            nearest = int(np.argmin(np.linalg.norm(centers_b[:, :2]-median[:2], axis=1)))
            record['nearest_lane'] = nearest
            # A placed tool may extend along a lane, but its median must lie
            # inside the tray footprint; the held object is excluded by z.
            half_width = max(float(np.linalg.norm(corners_b[nearest, 0, :2]-corners_b[nearest, 1, :2])),
                             float(np.linalg.norm(corners_b[nearest, 1, :2]-corners_b[nearest, 2, :2])))/2
            near_lane = float(np.linalg.norm(centers_b[nearest, :2]-median[:2])) <= max(.08, half_width)
            if -.015 <= height <= .045 and near_lane:
                occupied.add(nearest)
                record['occupies_lane'] = True
            else:
                record['occupies_lane'] = False
        else:
            record['occupies_lane'] = False
        objects.append(record)
    free = [i for i in range(5) if i not in occupied]
    if not free:
        selected = None
    elif selection == 'nearest_tcp':
        # The robot's measured TCP breaks ties; the instrument class is not used.
        selected = min(free, key=lambda i: (float(np.linalg.norm(centers_b[i, :2]-ee_position_b[:2])), i))
    elif selection == 'center_free':
        # Counterfactual test: ignore TCP and class; choose the most central free lane.
        selected = min(free, key=lambda i: (abs(i-2), i))
    else:
        raise ValueError(f'Unknown tray-lane selection strategy: {selection}')
    result = dict(contract='vision_checked_tray_lane_v1', camera='cam_tray',
                  detector='RF-DETR-Seg B', detector_threshold=detector.threshold,
                  occupancy_source='predicted instance masks + measured depth',
                  target_class_used_for_selection=False,
                  selection_strategy=selection,
                  status='no_free_lane' if selected is None else 'target_selected',
                  selected_lane=selected,
                  selected_lane_label=NAMES[selected] if selected is not None else None,
                  target_slot_b=centers_b[selected].tolist() if selected is not None else None,
                  free_lanes=free, occupied_lanes=sorted(occupied),
                  detections=objects,
                  limitation='Discrete calibrated lanes; no continuous free-space optimization')
    return result, uv


def draw_overlay(rgb, polygons_uv, result, path):
    image = Image.fromarray(rgb).convert('RGB')
    d = ImageDraw.Draw(image, 'RGBA')
    for i, poly in enumerate(polygons_uv):
        xy = [tuple(map(float, p)) for p in poly]
        color = (230, 66, 53, 80) if i in result['occupied_lanes'] else (19, 166, 114, 70)
        if i == result['selected_lane']:
            color = (255, 196, 34, 115)
        d.polygon(xy, fill=color)
        d.line(xy+[xy[0]], fill=(18, 43, 56, 255), width=3)
        c = np.mean(poly, axis=0)
        d.text((float(c[0])-8, float(c[1])-8), str(i), fill=(0, 0, 0, 255))
    for obj in result['detections']:
        x1, y1, x2, y2 = obj['bbox_xyxy']
        color = (210, 52, 43, 255) if obj['occupies_lane'] else (63, 80, 93, 255)
        d.rectangle((x1, y1, x2, y2), outline=color, width=3)
    image.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sensor-npz', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--threshold', type=float, default=.1)
    p.add_argument('--selection', choices=('nearest_tcp', 'center_free'), default='nearest_tcp')
    a = p.parse_args()
    with np.load(a.sensor_npz, allow_pickle=False) as z:
        data = {name: z[name].copy() for name in
                ('rgb', 'depth', 'intrinsics', 'position_b', 'quaternion_b_ros',
                 'slot_centers_b', 'slot_corners_b', 'floor_z_b', 'ee_position_b')}
    from instrument_bridge.api import InstrumentDetector
    detector = InstrumentDetector(model='B', threshold=a.threshold)
    result, uv = infer(data['rgb'], data['depth'], data['intrinsics'],
                       data['position_b'], data['quaternion_b_ros'],
                       data['slot_centers_b'], data['slot_corners_b'],
                       float(data['floor_z_b']), data['ee_position_b'], detector, a.selection)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    result['sensor_bundle'] = str(a.sensor_npz.resolve())
    result['overlay'] = str(a.output.with_suffix('.png').resolve())
    a.output.write_text(json.dumps(result, indent=2)+'\n')
    draw_overlay(data['rgb'], uv, result, a.output.with_suffix('.png'))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
