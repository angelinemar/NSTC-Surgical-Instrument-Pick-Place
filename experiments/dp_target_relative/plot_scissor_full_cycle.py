"""Create readable 2D/3D failure-location figures from completed full cycles."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import numpy as np

from workspace_root import workspace_root

ROOT = workspace_root()


def workspace_regions():
    layout = json.loads((ROOT / "versions/6.0/env/scene_layout.json").read_text())
    x0, x1 = layout["grid_x"]
    y0, y1 = layout["grid_y"]
    center = np.asarray(layout["tray_xy"], dtype=float)
    length, width = layout["tray_dimensions_local_xy"]
    yaw = np.deg2rad(layout["tray_yaw_deg"])
    along = np.array([np.cos(yaw), np.sin(yaw)])
    across = np.array([-np.sin(yaw), np.cos(yaw)])
    tray = np.asarray([center + a * along * length / 2 + b * across * width / 2
                       for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    return (x0, y0, x1-x0, y1-y0), tray


def stage(row):
    if row.get("place_success"):
        return "Success"
    if not row.get("pick_started"):
        return "Setup failure"
    if not row.get("lift_success"):
        return "Pick failure"
    if not row.get("place_started"):
        return "Transfer failure"
    return "Place failure"


def point(row, *keys):
    for key in keys:
        value = row.get(key)
        if isinstance(value, list) and len(value) == 3 and np.isfinite(value).all():
            return np.asarray(value, dtype=float)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    folder = args.root.resolve()
    rows = json.loads((folder / "results.json").read_text())
    if not rows:
        raise SystemExit("No completed trials to plot")
    palette = {"Success": "#147d64", "Setup failure": "#6c7280",
               "Pick failure": "#c74135", "Transfer failure": "#a9538a",
               "Place failure": "#d88619"}
    grid, tray = workspace_regions()
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), constrained_layout=True)
    for ax in axes:
        ax.add_patch(Rectangle(grid[:2], grid[2], grid[3], linewidth=1.1,
                               edgecolor="#4c6f98", facecolor="#e9f1f8", alpha=.5,
                               zorder=0))
        ax.add_patch(Polygon(tray, closed=True, linewidth=1.3,
                             edgecolor="#6b659b", facecolor="#eeebf8", alpha=.65,
                             zorder=0))
    axes[0].text(grid[0]+.01, grid[1]+grid[3]-.05, "Source spawn grid",
                 fontsize=8, color="#34577d")
    axes[1].text(float(tray[:,0].min())+.01, float(tray[:,1].min())+.015,
                 "Tray footprint", fontsize=8, color="#514a80")
    failure_rows = []
    for row in rows:
        label = stage(row)
        source = point(row, "initial_object_center_w")
        target = point(row, "place_target_w", "fsm_transfer_target_w")
        if source is not None:
            axes[0].scatter(source[0], source[1], c=palette[label], s=56, alpha=.82,
                            edgecolors="white", linewidths=.5)
            if label != "Success" and len(rows) <= 25:
                axes[0].annotate(str(row["trial"]), source[:2], xytext=(4, 3),
                                 textcoords="offset points", fontsize=7)
        if target is not None:
            axes[1].scatter(target[0], target[1], c=palette[label], s=56, alpha=.82,
                            edgecolors="white", linewidths=.5)
            if label in ("Place failure", "Transfer failure") and len(rows) <= 25:
                axes[1].annotate(str(row["trial"]), target[:2], xytext=(4, 3),
                                 textcoords="offset points", fontsize=7)
        end = point(row, "place_final_object_center_w", "pick_final_object_center_w")
        if end is not None:
            axes[2].scatter(end[0], end[1], c=palette[label], marker="x", s=68,
                            alpha=.82, linewidths=1.8)
            if label != "Success" and len(rows) <= 25:
                axes[2].annotate(str(row["trial"]), end[:2], xytext=(4, 3),
                                 textcoords="offset points", fontsize=7)
        if label != "Success":
            failure_rows.append({
                "trial": row["trial"], "failure_stage": label,
                "occupied_other_instruments": row.get("initial_tray_occupancy_count"),
                "source_world_xyz_m": source.tolist() if source is not None else None,
                "camera_target_world_xyz_m": target.tolist() if target is not None else None,
                "final_instrument_world_xyz_m": end.tolist() if end is not None else None,
                "final_to_target_xy_mm": round(float(np.linalg.norm(end[:2]-target[:2])*1000), 1)
                    if end is not None and target is not None else None,
                "observed_condition": row.get("observed_failure_condition"),
            })
    with (folder / "failure_locations.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(failure_rows[0]) if failure_rows else
                                ["trial", "failure_stage", "occupied_other_instruments",
                                 "source_world_xyz_m", "camera_target_world_xyz_m",
                                 "final_instrument_world_xyz_m", "final_to_target_xy_mm",
                                 "observed_condition"])
        writer.writeheader()
        for row in failure_rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, list) else value
                             for key, value in row.items()})
    axes[0].set_title("Scissor start in source spawn grid")
    axes[1].set_title("Camera-selected target in tray")
    axes[2].set_title("Final Scissor position after each trial")
    for ax in axes:
        ax.set_xlabel("World X (m)")
        ax.set_ylabel("World Y (m)")
        ax.grid(alpha=.2)
        ax.set_aspect("equal", adjustable="datalim")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=color, label=name)
               for name, color in palette.items() if any(stage(r) == name for r in rows)]
    fig.legend(handles=handles, loc="lower center", ncol=min(5, len(handles)), frameon=False)
    fig.suptitle(f"Scissor full cycle | green = success, orange = Place failure | {len(rows)}/100 valid", fontsize=13)
    fig.savefig(folder / "outcome_locations_2d.png", dpi=180, facecolor="white")
    plt.close(fig)

    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(*np.vstack((tray, tray[0])).T, np.full(5, .003), color="#6b659b", linewidth=2)
    gx, gy, gw, gh = grid
    grid_outline = np.array([[gx,gy],[gx+gw,gy],[gx+gw,gy+gh],[gx,gy+gh],[gx,gy]])
    ax.plot(*grid_outline.T, np.full(5, .003), color="#4c6f98", linewidth=1.6)
    for row in rows:
        label = stage(row)
        start = point(row, "initial_object_center_w")
        end = point(row, "place_final_object_center_w", "pick_final_object_center_w")
        target = point(row, "place_target_w", "fsm_transfer_target_w")
        if start is not None:
            ax.scatter(*start, color=palette[label], marker="o", s=32, alpha=.7)
        if end is not None:
            ax.scatter(*end, color=palette[label], marker="x", s=50)
            if label != "Success" and len(rows) <= 25:
                ax.text(*end, str(row["trial"]), size=7)
        if target is not None and end is not None and label in ("Place failure", "Transfer failure"):
            ax.plot([end[0], target[0]], [end[1], target[1]], [end[2], target[2]],
                    color=palette[label], alpha=.45)
    ax.set_xlabel("World X (m)")
    ax.set_ylabel("World Y (m)")
    ax.set_zlabel("World Z (m)")
    ax.set_title(f"Source grid (blue) and tray (purple) | {len(rows)}/100 valid")
    fig.text(.1, .04, "Circles = start; crosses = final; lines = failure to selected tray target. Geometry is used for scoring only.", fontsize=9)
    fig.savefig(folder / "outcome_locations_3d.png", dpi=180, facecolor="white")
    plt.close(fig)
    conditions = {}
    for row in rows:
        if row.get("place_success"):
            continue
        name = row.get("observed_failure_condition", "unavailable")
        conditions[name] = conditions.get(name, 0) + 1
    if conditions:
        ordered = sorted(conditions.items(), key=lambda item: (-item[1], item[0]))
        fig, ax = plt.subplots(figsize=(12, max(3.5, .48 * len(ordered) + 1.6)), constrained_layout=True)
        ys = np.arange(len(ordered))
        ax.barh(ys, [count for _, count in ordered], color="#c85945")
        ax.set_yticks(ys, [name for name, _ in ordered])
        ax.invert_yaxis()
        ax.set_xlabel("Number of failed trials")
        ax.set_title(f"Observed failure conditions | {len(rows)}/100 completed")
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
        for y, (_, count) in zip(ys, ordered):
            ax.text(count + .05, y, str(count), va="center")
        ax.set_xlim(0, max(count for _, count in ordered) * 1.15 + .5)
        fig.savefig(folder / "failure_conditions.png", dpi=180, facecolor="white")
        plt.close(fig)
    print(folder / "outcome_locations_2d.png")
    print(folder / "outcome_locations_3d.png")


if __name__ == "__main__":
    main()
