"""Evaluate the trained Scissor Place checkpoint on new held-out tray-occupancy scenes.

Run after each of snapshots_2, snapshots_3, and snapshots_4 contains the requested number of
independent, test-only Scissor Place recordings. Expert actions and simulator
object poses are used for reset/scoring only; inference selects a target from
live tray RGB-D and RF-DETR B predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from workspace_root import workspace_root
import shutil

import h5py

ROOT = workspace_root()
REPO = Path(__file__).resolve().parents[2]
ISAAC = Path(os.environ.get("NSTC_ISAAC_PYTHON", ROOT / ".venv-isaacsim6/bin/python"))
PICK = REPO / "models/dp/target_relative/target_relative_dp_scissor_v1_20261103/checkpoint_best.pt"
PLACE = REPO / "models/dp/free_place/scissor_free_place_v2_20261129/checkpoint_best.pt"


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def valid_policy_trial(path: Path) -> bool:
    """Reject simulator/setup errors that occurred before a Place rollout."""
    try:
        row = json.loads(path.read_text())
        gif = row.get("gif")
        return (row.get("trial_complete") is True
                and row.get("place_started") is True
                and bool(gif) and Path(gif).is_file())
    except (OSError, ValueError):
        return False


def archive_invalid_attempt(trial: Path) -> None:
    number = 1
    while (trial.parent / f"invalid_{trial.name}_attempt_{number:02d}").exists():
        number += 1
    destination = trial.parent / f"invalid_{trial.name}_attempt_{number:02d}"
    shutil.move(str(trial), str(destination))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--occupancy", type=int, choices=(2, 3, 4), required=True)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    if not 1 <= args.limit <= 1000:
        parser.error("--limit must be 1..1000")

    folder = args.root.resolve()
    snapshots = sorted((folder / f"snapshots_{args.occupancy}" / "place_policy/scissor").glob("episode_*.h5"))
    if len(snapshots) < args.limit:
        parser.error(f"Need {args.limit} new test snapshots for occupancy {args.occupancy}; found {len(snapshots)}")
    snapshots = snapshots[:args.limit]
    for snapshot in snapshots:
        with h5py.File(snapshot) as h5:
            observed = json.loads(h5.attrs["initial_tray_objects"])
            if h5.attrs["dataset_split"] != "test" or h5.attrs["policy_skill"] != "place" or len(observed) != args.occupancy:
                raise ValueError(f"Invalid held-out occupancy snapshot: {snapshot}")

    output = folder / f"inference_{args.occupancy}"
    output.mkdir(parents=True, exist_ok=True)
    plan = {
        "contract": "scissor_place_occupancy_heldout_v1",
        "occupancy": args.occupancy,
        "trial_count": args.limit,
        "checkpoint_sha256": sha256(PLACE),
        "target_source": "live_tray_rgbd_rfdetr_b",
        "snapshots": [{"path": str(p), "sha256": sha256(p)} for p in snapshots],
    }
    plan_path = output / "plan.json"
    if plan_path.exists():
        previous = json.loads(plan_path.read_text())
        fixed_keys = ("contract", "occupancy", "checkpoint_sha256", "target_source")
        same_protocol = all(previous.get(key) == plan.get(key) for key in fixed_keys)
        previous_snapshots = previous.get("snapshots", [])
        extends_unchanged_prefix = plan["snapshots"][:len(previous_snapshots)] == previous_snapshots
        if not (same_protocol and extends_unchanged_prefix
                and plan["trial_count"] >= previous.get("trial_count", 0)):
            raise RuntimeError("Frozen plan changed; use a new output directory")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")

    env = os.environ.copy()
    env["OMNI_KIT_ACCEPT_EULA"] = "yes"
    env["NSTC_WORKSPACE_ROOT"] = str(ROOT)
    env["NSTC_REPO_ROOT"] = str(REPO)
    env["PYTHONPATH"] = ":".join(map(str, (REPO, REPO / "experiments", ROOT / "versions/6.0", ROOT / "versions/6.0/compat")))
    rows = []
    for index, snapshot in enumerate(snapshots, 1):
        trial = output / f"trial_{index:02d}"
        result_path = trial / "result.json"
        # An EOFError before Place starts is a simulator failure, not a policy
        # failure. Preserve its evidence and retry the same held-out start.
        if trial.exists() and not valid_policy_trial(result_path):
            archive_invalid_attempt(trial)
            print(f"{args.occupancy} occupied | trial {index} invalid simulator setup; retrying same start", flush=True)
        if not result_path.exists():
            command = [str(ISAAC), str(REPO / "evaluation/dp_trial.py"),
                       "--snapshot", str(snapshot), "--snapshot-split", "test",
                       "--skill", "place", "--pick", str(PICK), "--place", str(PLACE),
                       "--object", "scissor", "--mode", "grid", "--seed", str(20261202 + 100 * args.occupancy + index),
                       "--output", str(trial), "--max-steps", "400", "--vision-tray-target",
                       "--tray-target-source", "observed_free_space", "--headless"]
            with (output / f"trial_{index:02d}.log").open("w") as log:
                process = subprocess.Popen(command, cwd=ROOT / "versions/6.0", env=env,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                started = time.monotonic()
                result_seen = None
                while process.poll() is None:
                    if result_path.exists():
                        try:
                            complete = json.loads(result_path.read_text()).get("trial_complete") is True
                        except (OSError, json.JSONDecodeError):
                            complete = False
                        if complete and result_seen is None:
                            result_seen = time.monotonic()
                        if complete and time.monotonic() - result_seen >= 5:
                            # Isaac Kit can hang after writing the final GIF and result.
                            os.killpg(process.pid, signal.SIGTERM)
                            try:
                                process.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                os.killpg(process.pid, signal.SIGKILL)
                                process.wait()
                            break
                    if time.monotonic() - started > 600:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                        raise RuntimeError(f"Trial timed out without a completed result: {trial}")
                    time.sleep(3)
                if not result_path.exists():
                    raise RuntimeError(f"Trial exited without a result (code {process.returncode}): {trial}")
        if not valid_policy_trial(result_path):
            archive_invalid_attempt(trial)
            raise RuntimeError(f"Simulator/setup failure archived; rerun to retry this trial: {trial}")
        result = json.loads(result_path.read_text())
        if (not result.get("trial_complete")
                or result.get("place_sha256") != plan["checkpoint_sha256"]
                or result.get("reset", {}).get("source") != str(snapshot)):
            raise RuntimeError(f"Incomplete or mismatched trial: {result_path}")
        row = {"trial": index, "snapshot": str(snapshot), "occupancy": args.occupancy,
               "success": bool(result.get("place_success")), "failure": result.get("failure"),
               "gif": result.get("gif"), "vision_target_slot_b": result.get("vision_target_slot_b")}
        rows.append(row)
        (output / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(f"{args.occupancy} occupied | {index}/{args.limit} | {'SUCCESS' if row['success'] else 'FAIL'} | {sum(x['success'] for x in rows)}/{len(rows)}", flush=True)

    summary = {"occupancy": args.occupancy, "attempts": len(rows),
               "successes": sum(x["success"] for x in rows),
               "failures": sum(not x["success"] for x in rows)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
