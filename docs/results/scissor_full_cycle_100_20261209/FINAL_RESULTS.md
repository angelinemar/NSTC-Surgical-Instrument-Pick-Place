# Scissor full-cycle benchmark — final result

**Completed:** 100 valid episodes, using the trained Scissor Pick and Place checkpoints listed in [model_manifest.json](model_manifest.json). The checkpoint SHA-256 values match in all 100 per-trial result files. Every valid episode has a [GIF and MP4](GIF_INDEX.html) from start through final outcome.

| Outcome | Result |
|---|---:|
| Pick reaches stable 100 mm lift | 100/100 |
| Place succeeds after that Pick | 30/100 |
| Complete Pick-to-Place chain | **30/100** |
| Chain success with 3 other tools already in tray | 20/52 (38.5%) |
| Chain success with 4 other tools already in tray | 10/48 (20.8%) |

The 100 valid episodes use randomized Scissor source grid cells and yaw. Another three or four instruments occupy the tray. A further **52 pre-policy attempts** were archived and retried with new seeds, and are not part of the 100 model-episode denominator. None of their available event logs shows a trained Pick beginning; 33 have no event log, so their specific setup failure cannot be determined from events alone. The watchdog resumed the runner once, at 97 valid episodes, without discarding completed trials.

## What controlled the robot

The recorder FSM moved the robot from home to a Pick hover position using simulator object pose for this **scripted approach only**. Trained Pick then controlled its entire local window. Its target was estimated from live front RGB-D and an RF-DETR B Scissor mask. A tray RGB-D view and RF-DETR B occupied-object masks selected a free target. The trained Place checkpoint controlled transfer, lowering, opening, and retreat. No expert action trajectory or simulator object pose was fed to either trained policy. This is a **hybrid simulation test**, not an end-to-end vision-only home-to-tray policy.

## Where the 70 chains failed

All 70 counted failures reached Place; the runner classified their final measured conditions as follows. These are observations at the failed endpoint, not proven underlying causes.

| Observed final condition | Trials |
|---|---:|
| Instrument center more than 8 mm from selected target | 34 |
| Gripper did not finish open | 19 |
| Instrument released outside tray footprint | 14 |
| Physical Place gate not sustained for 12 control steps | 2 |
| Robot TCP did not clear the instrument | 1 |

The runner's broad failure code is `place_timeout` for all 70; the table above uses the saved physical telemetry to distinguish what was observed. [2D locations](outcome_locations_2d.png) and [3D locations](outcome_locations_3d.png) mark the source grid, tray, selected target, and final instrument position. [failure_locations.csv](failure_locations.csv) gives each failed trial's coordinates and distance to target in millimeters. [failure_conditions.png](failure_conditions.png) shows the category counts.

## Evidence files

- [results.csv](results.csv), [results.json](results.json), and [summary.json](summary.json): all trial outcomes and denominators.
- [GIF gallery](GIF_INDEX.html): one full-episode GIF and MP4 for each of the 100 valid trials; each trial folder also contains `events.jsonl`, `actions.jsonl`, perception output, and a simulator log.
- [plan.json](plan.json) and [model_manifest.json](model_manifest.json): frozen protocol, model paths, and checkpoint hashes.
- `invalid_trial_*`: archived pre-policy attempts, separate from the 100 valid model episodes.

The previous 92/100 Pick-only and 89/100 Place-only results used different starting conditions. They are **not** directly comparable to this full-cycle 30/100 rate. In particular, the Place-only evaluation began from held-out Place starts, whereas these 100 Place runs began from the robot state produced by a learned Pick.
