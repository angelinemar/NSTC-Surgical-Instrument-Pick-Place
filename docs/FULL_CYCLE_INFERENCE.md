# Released RF-DETR + DP inference

This branch contains 17 trained checkpoints in Git LFS: RF-DETR-Seg A and B; twelve target-relative DP Pick/Place models (ten specialists and two joint); two earlier six-camera visual DP baselines; and the newer Scissor free-target Place model. `models/MODEL_MANIFEST.json` records their paths, sizes and SHA-256 hashes. Raw H5 demonstrations, image datasets, Python environments and Isaac Sim are workstation data, not Git assets.

## Run the current full cycle

From this repository in the NSTC workspace:

```bash
git lfs pull
./scripts/launchers/full_cycle6.sh check
./scripts/launchers/full_cycle6.sh run --limit 100
./scripts/launchers/full_cycle6.sh status
./scripts/launchers/full_cycle6.sh export
```

The runner saves a frozen plan, per-trial logs, JSON results, action and event traces, GIFs, summary and plots in `NSTC/datasets/DP_evaluation/scissor_full_cycle_repo_v1/`. Running the same command again resumes valid completed trials. A changed model or evaluation-code hash requires a new output directory (`NSTC_FULL_CYCLE_OUTPUT`). `check` verifies local dependencies and real LFS files. The checkpoints are best-validation weights, not expert action replay.

The local workspace must provide Isaac Sim 6 code at `versions/6.0`, `.venv-isaacsim6`, `.venv-dp`, `.venv-rfdetr`, and recorded data under `datasets/DP datasets/NSTC`. Override locations with `NSTC_WORKSPACE_ROOT`, `NSTC_ISAAC_PYTHON`, `NSTC_DP_PYTHON`, or `NSTC_RFDETR_PYTHON`. The launcher does not install a simulator or GPU driver.

## What each stage uses

| Stage | Controller and evidence |
|---|---|
| Home to Pick hover | Recorder FSM; uses simulator object pose for this approach stage. |
| Pick | Live front RGB-D → RF-DETR B Scissor mask → calibrated depth pose; trained Scissor Pick predicts TCP and gripper actions. |
| Find destination | Live tray RGB-D → RF-DETR B occupancy masks → measured free tray footprint → robot-base target. |
| Transfer and Place | Newer trained Scissor Place predicts transfer, lowering, opening and retreat. |
| Scoring | Simulator physics checks actual lift and final placement; truth is not fed to either DP checkpoint. |

Both DP models use two recent 16-value robot states and a target-relative pose. RGB is used upstream for target estimation, not directly as a DP tensor. The camera target is locked during a trial. This is a hybrid full-cycle simulation benchmark because the initial FSM approach uses simulator truth.

The earlier saved full-cycle run at `datasets/DP_evaluation/scissor_full_cycle_100_final_20261209/` had 100 valid Scissor episodes, 100 Pick lifts and 30 completed Places. It is a different protocol from the 92/100 isolated Pick and 89/100 known-slot joint Place tests. Do not merge those denominators or claim a new branch run from old evidence. See `experiments/dp_target_relative/SCISSOR_FULL_CYCLE_100.md` for scoring details.
