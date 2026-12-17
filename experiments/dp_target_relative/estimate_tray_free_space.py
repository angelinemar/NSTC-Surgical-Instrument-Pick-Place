"""Infer a continuous free placement point from a live tray RGB-D frame.

The tray floor outline and height are measured from RGB-D. RF-DETR masks mark
placed instruments. No preconfigured lane centers or target-class slot enter
the estimator. Camera calibration and the instrument footprint are required.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]

from estimate_tray_empty_slot import mask_points_b, rotation_wxyz


def asset_footprints():
    csv_path = REPO/'models/geometry/asset_dimensions_and_provenance.csv'
    with csv_path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    return {r['class']:(float(r['usd_bound_L_mm'])/1000,
                         float(r['usd_bound_W_mm'])/1000) for r in rows}


def backproject(rgb, depth, k, position_b, quat_b_ros):
    h,w = depth.shape
    v,u = np.mgrid[:h,:w]
    z = np.asarray(depth,dtype=np.float64)
    rays = np.stack(((u-k[0,2])*z/k[0,0],(v-k[1,2])*z/k[1,1],z),axis=-1)
    xyz = rotation_wxyz(quat_b_ros).apply(rays.reshape(-1,3)).reshape(h,w,3)
    return xyz+position_b


def detect_floor(rgb, depth, points_b):
    hsv = cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    gray = ((hsv[:,:,1]<55)&(hsv[:,:,2]>35)&(hsv[:,:,2]<250)
            &np.isfinite(depth)&(depth>.05)&(depth<3))
    z = points_b[:,:,2][gray]
    if len(z)<15000:
        raise RuntimeError('Tray floor has insufficient visible low-saturation depth pixels')
    lower,upper = np.percentile(z,[1,99])
    edges = np.arange(np.floor(lower/.004)*.004,np.ceil(upper/.004)*.004+.004,.004)
    hist,edges = np.histogram(z,bins=edges)
    mode = float((edges[hist.argmax()]+edges[hist.argmax()+1])/2)
    floor = (gray & (np.abs(points_b[:,:,2]-mode)<.004)).astype(np.uint8)
    count,labels,stats,_ = cv2.connectedComponentsWithStats(floor,connectivity=8)
    if count<2:
        raise RuntimeError('Tray floor component absent')
    index = 1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    floor = (labels==index).astype(np.uint8)
    if floor.sum()<15000:
        raise RuntimeError('Visible tray floor component too small')
    ys,xs = np.where(floor)
    rect = cv2.minAreaRect(np.column_stack((xs,ys)).astype(np.float32))
    center = np.asarray(rect[0],dtype=float)
    polygon = cv2.boxPoints(rect).astype(float)
    # The imaged tray-floor perimeter includes a narrow lip; leave a small
    # visible margin. This is a pixel-space safety margin, not a target pose.
    inner = center+(polygon-center)*.94
    # The 4 mm histogram only locates the floor component. Recover its actual
    # measured height from that component before exporting a robot target.
    floor_z=float(np.median(points_b[:,:,2][floor.astype(bool)]))
    return floor_z,floor,inner,rect


def floor_intersection(u,v,k,position_b,quat_b_ros,floor_z):
    ray_camera = np.asarray([(u-k[0,2])/k[0,0],(v-k[1,2])/k[1,1],1.],dtype=float)
    ray_base = rotation_wxyz(quat_b_ros).apply(ray_camera)
    t = (floor_z-position_b[2])/ray_base[2]
    if not np.isfinite(t) or t<=0:
        raise ValueError('Candidate ray does not intersect the visible tray floor')
    return position_b+t*ray_base


def footprint_polygon(center,major,minor,length_px,width_px):
    c=np.asarray(center,dtype=float)
    return np.asarray([c-major*width_px/2-minor*length_px/2,
                       c+major*width_px/2-minor*length_px/2,
                       c+major*width_px/2+minor*length_px/2,
                       c-major*width_px/2+minor*length_px/2],dtype=float)


def infer(rgb,depth,k,position_b,quat_b_ros,ee_position_b,instrument,detector):
    if rgb.shape[:2]!=depth.shape or rgb.dtype!=np.uint8:
        raise ValueError('Expected aligned RGB and depth')
    sizes=asset_footprints()
    if instrument not in sizes:
        raise ValueError(f'Unknown instrument: {instrument}')
    points_b=backproject(rgb,depth,k,position_b,quat_b_ros)
    floor_z,floor_mask,inner,rect=detect_floor(rgb,depth,points_b)
    detections,masks=detector.predict(rgb,include_masks=False)
    occupancy=np.zeros(depth.shape,dtype=np.uint8)
    records=[]
    inner_i=np.round(inner).astype(np.int32)
    tray_region=np.zeros(depth.shape,dtype=np.uint8)
    cv2.fillConvexPoly(tray_region,inner_i,1)
    for obj,mask in zip(detections['objects'],masks):
        pts=mask_points_b(mask,depth,k,position_b,quat_b_ros)
        entry={key:obj[key] for key in ('class_name','score','bbox_xyxy','mask_area_px')}
        entry['valid_depth_points']=len(pts)
        if len(pts):
            median=np.median(pts,axis=0)
            entry['median_height_above_floor_m']=float(median[2]-floor_z)
            v,u=np.where(mask)
            inside=float(tray_region[v,u].mean()) if len(u) else 0.
            entry['mask_fraction_inside_tray']=inside
            placed=(-.015<=entry['median_height_above_floor_m']<=.045 and inside>.25)
            entry['on_tray']=bool(placed)
            if placed:
                occupancy[mask]=1
        else:
            entry['on_tray']=False
        records.append(entry)
    occupancy=cv2.dilate(occupancy,np.ones((5,5),np.uint8))
    # Recover the tray's two image axes from its observed floor rectangle.
    edges=[inner[(i+1)%4]-inner[i] for i in range(4)]
    edge_lengths=np.asarray([np.linalg.norm(edge) for edge in edges])
    major=edges[int(np.argmax(edge_lengths))].copy()
    minor=edges[int(np.argmin(edge_lengths))].copy()
    major/=np.linalg.norm(major)
    minor/=np.linalg.norm(minor)
    length_m,width_m=sizes[instrument]
    center_depth=float(np.median(depth[floor_mask.astype(bool)]))
    scale=float((k[0,0]+k[1,1])/2/center_depth)
    length_px=(length_m+.012)*scale
    width_px=(width_m+.015)*scale
    h,w=depth.shape
    choices=[]
    for v in range(0,h,4):
        for u in range(0,w,4):
            # A target point hidden by the gripper/robot is not verified free.
            if not tray_region[v,u] or not floor_mask[v,u]:continue
            poly=footprint_polygon((u,v),major,minor,length_px,width_px)
            if any(cv2.pointPolygonTest(inner.astype(np.float32),tuple(map(float,p)),False)<0 for p in poly):
                continue
            footprint=np.zeros(depth.shape,np.uint8)
            cv2.fillConvexPoly(footprint,np.round(poly).astype(np.int32),1)
            pixels=footprint.astype(bool)
            if not pixels.any() or np.any(occupancy[pixels]):continue
            visible=float(floor_mask[pixels].mean())
            if visible<.85:continue
            point=floor_intersection(u,v,k,position_b,quat_b_ros,floor_z)
            distance=float(np.linalg.norm(point[:2]-ee_position_b[:2]))
            choices.append((distance,-visible,u,v,point,poly))
    if not choices:
        return dict(contract='vision_tray_continuous_target_v1',status='no_verified_free_footprint',
                    camera='cam_tray',instrument=instrument,source='RGB-D floor + RF-DETR masks',
                    floor_z_b=floor_z,tray_floor_polygon_uv=inner.tolist(),
                    target_b=None,candidate_count=0,detections=records),inner,None
    distance,neg_visible,u,v,target,poly=min(choices,key=lambda x:(x[0],x[1]))
    result=dict(contract='vision_tray_continuous_target_v1',status='target_selected',
                camera='cam_tray',instrument=instrument,
                source='observed RGB-D tray floor + RF-DETR masks',
                no_preconfigured_lane_centers=True,
                floor_z_b=floor_z,tray_floor_polygon_uv=inner.tolist(),
                target_pixel_uv=[u,v],target_b=target.tolist(),
                target_footprint_uv=poly.tolist(),
                candidate_count=len(choices),visible_footprint_fraction=-neg_visible,
                measured_tcp_distance_m=distance,
                instrument_footprint_m=[length_m,width_m],detections=records)
    return result,inner,poly


def overlay(rgb,inner,poly,result,path):
    image=Image.fromarray(rgb).convert('RGB')
    draw=ImageDraw.Draw(image,'RGBA')
    outline=[tuple(map(float,p)) for p in inner]
    draw.line(outline+[outline[0]],fill=(255,255,255,255),width=3)
    if poly is not None:
        target=[tuple(map(float,p)) for p in poly]
        draw.polygon(target,fill=(255,199,0,90))
        draw.line(target+[target[0]],fill=(255,170,0,255),width=3)
        u,v=result['target_pixel_uv']
        draw.ellipse((u-5,v-5,u+5,v+5),fill=(255,0,0,255))
    for obj in result['detections']:
        if obj['on_tray']:
            x1,y1,x2,y2=obj['bbox_xyxy']
            draw.rectangle((x1,y1,x2,y2),outline=(230,50,40,255),width=3)
    image.save(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sensor-npz',type=Path,required=True)
    p.add_argument('--instrument',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--threshold',type=float,default=.1)
    a=p.parse_args()
    with np.load(a.sensor_npz) as z:
        data={key:z[key].copy() for key in ('rgb','depth','intrinsics','position_b','quaternion_b_ros','ee_position_b')}
    from instrument_bridge.api import InstrumentDetector
    detector=InstrumentDetector(model='B',threshold=a.threshold)
    result,inner,poly=infer(data['rgb'],data['depth'],data['intrinsics'],data['position_b'],
                            data['quaternion_b_ros'],data['ee_position_b'],a.instrument,detector)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    result['sensor_bundle']=str(a.sensor_npz.resolve())
    result['overlay']=str(a.output.with_suffix('.png').resolve())
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    overlay(data['rgb'],inner,poly,result,a.output.with_suffix('.png'))
    print(json.dumps({key:result[key] for key in ('status','candidate_count','target_b')},indent=2))


if __name__=='__main__':main()
