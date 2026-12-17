"""Resumable 100-scene Scissor chain: FSM setup, trained Pick and full Place.

This is a hybrid simulation benchmark. The FSM approach uses simulator object
pose; neither policy receives that pose. Pick receives RF-DETR B front RGB-D
pose, and Place receives a tray-camera free-space target. The Place checkpoint
was trained on MOVE_TO_TARGET through RETREAT, so it controls transport too.
Three or four non-target instruments are spawned in the tray.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from workspace_root import workspace_root

REPO = Path(__file__).resolve().parents[2]
ROOT = workspace_root()
ISAAC = Path(os.environ.get("NSTC_ISAAC_PYTHON", ROOT / ".venv-isaacsim6/bin/python"))
PICK = REPO / "models/dp/target_relative/target_relative_dp_scissor_v1_20261103/checkpoint_best.pt"
PLACE = REPO / "models/dp/free_place/scissor_free_place_v2_20261129/checkpoint_best.pt"
DEFAULT_ROOT = ROOT / "datasets/DP_evaluation/scissor_full_cycle_repo_v1"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_result(path: Path) -> dict | None:
    try:
        row = json.loads(path.read_text())
        return row if row.get("trial_complete") else None
    except (OSError, json.JSONDecodeError):
        return None


def valid_episode(row: dict | None) -> bool:
    """An episode counts only after the trained Pick stage actually started."""
    return bool(row and row.get("pick_started") and row.get("trial_complete")
                and not str(row.get("failure", "")).startswith(("EOFError", "FileNotFoundError")))


def observed_condition(trial: Path, row: dict) -> str:
    if row.get("place_success"):
        return "physical Place gate passed"
    if not row.get("pick_started"):
        return "setup/FSM approach stopped before Pick"
    path = trial / "actions.jsonl"
    try:
        actions = [json.loads(line) for line in path.read_text().splitlines()]
    except (OSError, json.JSONDecodeError):
        actions = []
    skill = "place" if row.get("place_started") else "pick"
    actions = [item for item in actions if item.get("skill") == skill]
    if not actions:
        return f"{skill} had no recorded action"
    if skill == "pick":
        if min(item["action"][7] for item in actions) >= 0:
            return "Pick never commanded CLOSE"
        initial = row.get("initial_object_center_w")
        if initial:
            rise = max(item["object_center_for_scoring"][2] - initial[2] for item in actions)
            if rise < .035:
                return "Pick commanded CLOSE but instrument never rose 35 mm"
            if rise < .10:
                return "Pick lifted instrument but never reached 100 mm"
        return "Pick did not sustain the physical lift gate"
    last = actions[-1]
    comp = last.get("place_components") or {}
    if comp.get("fingers_open") and not comp.get("inside_slot"):
        return "Place released instrument outside tray footprint"
    if not comp.get("fingers_open"):
        return "Place did not finish with open gripper"
    if not comp.get("inside_slot"):
        return "Place instrument remained outside tray footprint"
    if comp.get("center_error_m", 0) > .008:
        return "Place center outside 8 mm target tolerance"
    if comp.get("axis_error_deg", 0) > 8:
        return "Place axis outside 8 degree tolerance"
    if not comp.get("settled"):
        return "Place instrument did not settle"
    if not comp.get("ee_clear"):
        return "Place robot TCP did not clear instrument"
    return "Place gate not sustained for 12 control steps"


def summary(rows: list[dict]) -> dict:
    completed = len(rows)
    pick = sum(bool(r.get("lift_success")) for r in rows)
    reached_place = sum(bool(r.get("place_started")) for r in rows)
    placed = sum(bool(r.get("place_success")) for r in rows)
    occupied = {str(n): sum(r.get("initial_tray_occupancy_count") == n for r in rows) for n in (3, 4)}
    successes = {str(n): sum(r.get("initial_tray_occupancy_count") == n and r.get("place_success") for r in rows) for n in (3, 4)}
    failures = {}
    observed = {}
    for r in rows:
        if r.get("place_success"):
            continue
        stage = "setup" if not r.get("pick_started") else "pick" if not r.get("lift_success") else "transfer" if not r.get("place_started") else "place"
        reason = f"{stage}: {r.get('failure') or 'physical gate failed'}"
        failures[reason] = failures.get(reason, 0) + 1
        condition = r.get("observed_failure_condition", "unavailable")
        observed[condition] = observed.get(condition, 0) + 1
    return {"contract": "scissor_full_cycle_100_v1", "completed": completed, "planned": 100,
            "pick_success": pick, "pick_rate_pct": 100 * pick / completed if completed else None,
            "place_started": reached_place, "place_success": placed,
            "place_given_started_pct": 100 * placed / reached_place if reached_place else None,
            "full_cycle_success": placed, "full_cycle_rate_pct": 100 * placed / completed if completed else None,
            "occupancy_attempts": occupied, "occupancy_success": successes,
            "failure_reasons": failures, "observed_failure_conditions": observed}


def write_reports(folder: Path) -> None:
    rows = []
    for trial in sorted(folder.glob("trial_[0-9][0-9][0-9]")):
        row = read_result(trial / "result.json")
        if not valid_episode(row):
            continue
        row["trial"] = int(trial.name.split("_")[1])
        row["observed_failure_condition"] = observed_condition(trial, row)
        rows.append(row)
    (folder / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    report=summary(rows)
    report["invalid_setup_attempts"]=len(list(folder.glob("invalid_trial_*_attempt_*")))
    (folder / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    fields = ["trial", "seed", "initial_tray_occupancy_count", "initial_tray_objects", "pick_started", "lift_success", "place_started", "place_success", "failure", "observed_failure_condition", "initial_object_center_w", "pick_final_object_center_w", "vision_target_slot_b", "place_final_object_center_w", "gif"]
    with (folder / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row.get(key)) if isinstance(row.get(key), (list, dict)) else row.get(key) for key in fields})
    if rows:
        env = os.environ.copy()
        env["MPLCONFIGDIR"] = str(folder / ".matplotlib")
        subprocess.run([str(Path(os.environ.get("NSTC_DP_PYTHON", ROOT / ".venv-dp/bin/python"))),
                        str(REPO / "experiments/dp_target_relative/plot_scissor_full_cycle.py"),
                        str(folder)], env=env, check=True, stdout=subprocess.DEVNULL)


def run_one(folder: Path, index: int, plan: dict) -> None:
    trial = folder / f"trial_{index:03d}"
    result = trial / "result.json"
    for _ in range(10):
        row = read_result(result)
        if valid_episode(row):
            if row.get("pick_sha256") != plan["pick_sha256"] or row.get("place_sha256") != plan["place_sha256"]:
                raise RuntimeError(f"Checkpoint mismatch in existing trial {trial}")
            return
        prior_attempts = len(list(folder.glob(f"invalid_trial_{index:03d}_attempt_*")))
        if trial.exists():
            archived = folder / f"invalid_trial_{index:03d}_attempt_{prior_attempts + 1:02d}"
            trial.rename(archived)
            old_log=folder / f"trial_{index:03d}.log"
            if old_log.exists():
                old_log.rename(folder / f"invalid_trial_{index:03d}_attempt_{prior_attempts + 1:02d}.log")
            print(f"Invalid setup/transport excluded from model denominator: {archived.name}", flush=True)
            prior_attempts += 1
        command = [str(ISAAC), str(REPO / "evaluation/dp_trial.py"), "--full-cycle", "--skill", "both",
                   "--pick", str(PICK), "--place", str(PLACE), "--object", "scissor",
                   "--mode", "grid", "--seed", str(plan["seed_base"] + index + prior_attempts * 1000),
                   "--output", str(trial), "--max-steps", "400", "--headless",
                   "--learned-camera-pose", "--vision-tray-target", "--tray-target-source", "observed_free_space"]
        env = os.environ.copy()
        env.pop("P4_SESSION_CONFIG", None)
        env["OMNI_KIT_ACCEPT_EULA"] = "yes"
        env["NSTC_WORKSPACE_ROOT"] = str(ROOT)
        env["NSTC_REPO_ROOT"] = str(REPO)
        env["PYTHONPATH"] = ":".join(map(str, (REPO, REPO / "experiments", ROOT / "versions/6.0", ROOT / "versions/6.0/compat")))
        with (folder / f"trial_{index:03d}.log").open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT / "versions/6.0", env=env,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            start = time.monotonic()
            seen = None
            while process.poll() is None:
                row = read_result(result)
                if row is not None:
                    seen = seen or time.monotonic()
                    if time.monotonic() - seen > 6:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                        break
                if time.monotonic() - start > 1200:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    raise RuntimeError(f"Trial {index} exceeded 20 minutes; inspect {folder / f'trial_{index:03d}.log'}")
                time.sleep(3)
        row = read_result(result)
        if row is None:
            raise RuntimeError(f"Trial {index} ended without a complete result; inspect {folder / f'trial_{index:03d}.log'}")
        if valid_episode(row):
            print(f"{index}/100 valid | occupied={row.get('initial_tray_occupancy_count')} | Pick={'PASS' if row.get('lift_success') else 'FAIL'} | Place={'PASS' if row.get('place_success') else 'FAIL'} | {row.get('failure') or 'success'}", flush=True)
            return
    raise RuntimeError(f"Trial {index} could not produce a valid model rollout after 10 setup attempts")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    folder = args.root.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if args.status:
        rows = []
        for trial in sorted(folder.glob("trial_[0-9][0-9][0-9]")):
            row = read_result(trial / "result.json")
            if valid_episode(row):
                row["observed_failure_condition"] = observed_condition(trial, row)
                rows.append(row)
        report=summary(rows)
        report["invalid_setup_attempts"]=len(list(folder.glob("invalid_trial_*_attempt_*")))
        print(json.dumps(report, indent=2))
        return
    if not 1 <= args.limit <= 100:
        parser.error("--limit must be 1..100")
    plan = {"contract": "scissor_full_cycle_100_v1", "seed_base": 2026120900,
            "pick_sha256": digest(PICK), "place_sha256": digest(PLACE),
            "target_sources": {"pick": "live_front_RGBD_RFDETR_B", "place": "live_tray_RGBD_RFDETR_B_free_space"},
            "fsm_approach_object_pose": "simulator_truth_for_scripted_stage_only",
            "occupancy": "random_three_or_four_non_target_instruments",
            "source_spawn": "randomized_grid_cell_and_yaw",
            "place_checkpoint_window": "MOVE_TO_TARGET_through_RETREAT_including_transport",
            "place_sensor_contract": "target_slot_b_only_no_pick_target_pose",
            "dp_trial_sha256": digest(REPO / "evaluation/dp_trial.py"),
            "dp_contract_sha256": digest(REPO / "evaluation/dp_contract.py")}
    plan_path = folder / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise RuntimeError("Frozen benchmark plan changed; choose a new output directory")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    for index in range(1, args.limit + 1):
        run_one(folder, index, plan)
        write_reports(folder)
    print(json.dumps(summary(json.loads((folder / "results.json").read_text())), indent=2))


if __name__ == "__main__":
    main()
