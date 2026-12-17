# Scissor full-cycle benchmark

The benchmark runs 100 new seeded Isaac Sim scenes. Each scene places Scissor in a randomized source grid cell with randomized yaw, and randomly puts **three or four other instruments in the tray**. A trial is one uninterrupted simulation episode from the home pose through the final Place gate.

| Stage | Controller | Target source |
|---|---|---|
| Home to Pick hover | Recorder FSM | Simulator object pose, **only for this scripted setup stage** |
| Local Pick and stable 100 mm lift | Trained Scissor Pick checkpoint | Live front RGB-D, RF-DETR B mask, calibrated depth, locked pose |
| Select empty tray footprint | Camera planner | Live tray RGB-D and RF-DETR B occupancy mask |
| Transfer, lower, open, retreat | Trained Scissor Place checkpoint | Camera-selected empty target in robot base coordinates |
| Success scoring | Simulator physics | Actual instrument geometry, final pose, settling, gripper opening and robot clearance |

The model receives measured robot state and the camera-estimated target. No expert action trajectory or simulator object pose is passed to either checkpoint. The FSM approach *does* use simulator object pose. Therefore this is a hybrid simulation benchmark, not an end-to-end vision-only approach from home.

Pick uses its best-validation checkpoint from epoch 98 of `target_relative_dp_scissor_v1_20261103`; Place uses its best-validation checkpoint from epoch 81 of `scissor_free_place_v2_20261129`. Both are trained weights. RF-DETR B uses its `checkpoint_best_total.pth` for the front and tray views. Released model paths and SHA-256 digests are in `models/MODEL_MANIFEST.json`; each new run writes a `plan.json` with the two DP checkpoint hashes and evaluation-code hashes. The Place checkpoint was trained on `MOVE_TO_TARGET` through `RETREAT`; it controls transport as well as release. Its earlier 89/100 tests started from held-out Place demonstrations, whereas this benchmark starts Place from the actual state after a learned Pick. Those rates must not be directly equated.

Run or resume:

```bash
git lfs pull
./scripts/launchers/full_cycle6.sh check
./scripts/launchers/full_cycle6.sh run --limit 100
```

Check progress:

```bash
watch -n 2 './scripts/launchers/full_cycle6.sh status'
```

The watch view shows valid completed episodes, Pick and Place rates, tray occupancy, setup retries, failure conditions, the active trial, and recording counts. Use `Ctrl+C` to close only the watch view; the benchmark keeps running. If the runner exits, launch the same `run` command to resume from completed trials.

The new output is `datasets/DP_evaluation/scissor_full_cycle_repo_v1/`: `plan.json` identifies the frozen DP models and code; `summary.json` reports denominators; `results.csv` and `results.json` list every trial; `trial_###/events.jsonl` separates FSM, perception, and model ownership; `trial_###/actions.jsonl` contains physical telemetry; `trial_###/rollout_*.gif` and `rollout_*.mp4` record the complete episode with sampled Front, Top, and Tray views; `GIF_INDEX.html` is the gallery; `outcome_locations_2d.png`, `outcome_locations_3d.png`, `failure_conditions.png`, and `failure_locations.csv` show where and why trials failed. The 2D and 3D figures mark the source spawn grid and tray footprint, so a final point outside the tray can be interpreted spatially.

The figures use simulator coordinates **for scoring and analysis only**. The denominator is 100 valid model episodes. If scene setup fails before Pick starts, that attempt is archived under `invalid_trial_*` and the trial number is retried with a new seed; the count of invalid setup attempts is reported separately. Once Pick starts, the trial is counted even if Pick or Place fails. The `observed_failure_condition` field describes measured evidence (for example, release outside the tray), not a proven model root cause.
