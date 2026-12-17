# Scissor Place with a camera-selected empty destination

The earlier individual Place checkpoint was trained with a fixed class-assigned tray goal. Its recorded policy segment began at `LOWER_PLACE`; the preceding `MOVE_TO_TARGET` transfer was scripted. In the camera-selected free-space pilot, the target selector found a valid empty footprint in 50/50 held-out frames, but the old Place checkpoint succeeded in only 2/8 varied-goal physical trials. The 50/50 score measures target selection, not robot placement.

This experiment changes the **Place demonstration distribution and policy window**, not the 16D state / 16-step action network shape. The Scissor expert now chooses an unoccupied tray lane and a continuous in-lane offset. It records `MOVE_TO_TARGET → LOWER_PLACE → OPEN → RETREAT` as a single Place skill. The object is held at the start of that segment. The Scissor Pick checkpoint is unchanged.

Each successful H5 contains six 448-pixel RGB streams, measured robot state, expert TCP pose plus gripper actions, stage names, target pose, tray occupancy, and physical placement checks. Target and expert actions are training labels. At evaluation, live tray RGB-D, RF-DETR B masks, and camera calibration supply the Place target; no simulator object transform is fed to the policy.

Run in `/home/user/NSTC`:

```bash
./run-scissor-free-place.sh record
./run-scissor-free-place.sh audit
./run-scissor-free-place.sh train
./run-scissor-free-place.sh eval-one '/home/user/NSTC/datasets/DP_training/runs/NAME/checkpoint_best.pt'
./run-scissor-free-place.sh eval-paired '/home/user/NSTC/datasets/DP_training/runs/NAME/checkpoint_best.pt'
```

`record` continues from committed episodes and aims for 100 successful Scissor Place demonstrations, automatically split 70 train, 20 validation, 10 test. `train` uses batch 128, learning rate 1e-4, at most 100 epochs, patience 15, and W&B epoch logging. Run `audit` before training; it checks H5 integrity, stage coverage, split counts, and distinct targets. `eval-one` uses one held-out test snapshot, a live tray-camera target, and the trained Place checkpoint. It writes a GIF and per-step action trace to `datasets/DP_evaluation/scissor_free_place_v2/`. `eval-paired` runs all ten held-out starts through the old and new checkpoints with the **same** live target selector and writes a resumable result under `datasets/DP_evaluation/scissor_free_place_v2_paired/`.

The focused presentation is [`P3_SCISSOR_PICK_AND_FREE_PLACE_2026-11-29.pptx`](../../competition_report/course_submission/P3_SCISSOR_PICK_AND_FREE_PLACE_2026-11-29.pptx). Speaker notes distinguish established Scissor Pick results from the unverified new Place experiment.

Before reporting improvement, run the new and old Place checkpoints on the **same held-out starts and camera-selected targets**. Report physical success, reset invalids, timeouts, and tray occupancy separately. The previous 95/100 Place score used a known class slot and cannot be compared directly with arbitrary free-target placement.
