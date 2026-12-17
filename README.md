# Surgical Instrument Pick & Place

An IsaacLab recorder for five surgical instruments, standalone detector datasets, and Diffusion Policy (DP).

[Recorder](docs/RECORDER.md) · [Training](training/README.md) · [Inference](docs/INFERENCE.md) · [Branch workflow](docs/BRANCHES.md)

## Isaac Sim versions

This branch runs on the local Isaac Sim 6.0.1 environment. Start the separate
detector GUI with `./scripts/launchers/run_detection6.sh panel`. The original
5.1 source is preserved on `angel/detection-recorder-sim5.1`.
[Version setup, wide randomization, and tested commands](docs/ISAAC_VERSIONS.md).

## Trial 02: RF-DETR-Seg

[Commands, held-out camera/lighting protocol, masks and verified smoke tests](docs/TRIAL02_SEGMENTATION.md).
Use `./scripts/launchers/trial02.sh record` for the new 768-pixel hemisphere segmentation dataset.
Trial 01 metrics/checkpoints are archived separately. Full Trial 02 recording and training are user-run.

## Experiment C: mixed synthetic + DP

[Balanced train/valid/test splits, leakage audits and training command](docs/EXPERIMENT_C.md).

## Matched A1 / A2 / B comparison

[Corrected native-768 evaluation, results and presentation package](docs/EXPERIMENT_COMPARISON.md).
Older standalone evaluations used the 384-pixel checkpoint fallback; use the corrected matched reports.

## Pipeline

### Separate static detector collection

On `angel/detection-recorder`, run `.\RUN_DETECTION.ps1` for the independent
object-detection GUI: scattered instruments, ring + top views, native 448 DLAA,
PNG and COCO. [Setup, outputs, and held-out evaluation](detection/README.md).
The DP recorder below remains available through its separate entry point.

![Six-camera recording feeds independent DP and RF-DETR training and inference.](docs/media/pipeline.png)

One recording feeds Pick DP, Place DP, and a standalone RF-DETR detector.
RF-DETR is not an input to the current DP implementation.

**Recording is not training. A successful export does not prove model accuracy.**

## Open the control panel

Replace the placeholder with your checkout location and run from the project root.

```powershell
cd "<PROJECT_DIRECTORY>"
.\RUNME.ps1 -Mode panel
```

| Setting | New collection | Meaning |
| --- | --- | --- |
| Save skill | `both` | Save Pick and Place segments |
| Dataset purpose | `Both: DP + detector (recommended)` | One raw recording, two export targets |
| Recorded image size | `448` | More source detail; DP input remains 224 |
| Save raw to | New folder | Do not mix older calibration or resolution |
| Distractors | Selected range | One target; extra duplicates appear only on the table |
| Tray | Random / full / manual | Initial occupants use fixed slots |

Start with a few episodes. Inspect all six cameras and the **exported DP 224 images** before collecting at scale.

## Automatic Train / Valid / Test

The panel and CLI default to automatic episode splitting. Each successful
Pick/Place pair is assigned once; every frame and camera stays in that split.
Failed attempts consume no quota. Resume reads committed assignments and does
not move previously saved episodes. Each target run has its own balance.

```mermaid
flowchart LR
    A["Record selected grid"] --> B{"Successful complete episode?"}
    B -->|No| A
    B -->|Yes| C["Check committed counts per target and grid"]
    C --> D["Choose split with remaining quota"]
    D --> T["Train: 70%"]
    D --> V["Valid: 20%"]
    D --> E["Test: 10%"]
    T --> P["Keep Pick + Place + all cameras together"]
    V --> P
    E --> P
```

| Completed collection | Train | Valid | Test |
| --- | ---: | ---: | ---: |
| 1 episode | 1 | 0 | 0 |
| 2 episodes | 1 | 1 | 0 |
| 3 episodes | 1 | 1 | 1 |
| 10 grids x 10 cycles | 70 | 20 | 10 |
| Each grid in that 10-cycle collection | 7 | 2 | 1 |

Each block of ten successes per grid has a 7/2/1 quota. The allocator fills
global split deficits within those quotas. Partial cycles have approximate
ratios; fewer than three examples of a grid cannot represent it in all splits.
Yaw is still sampled randomly; 90-degree yaw bins break equal allocation scores,
but exact yaw, lighting, and distractor balance is not guaranteed.

```text
<OUTPUT>/sessions/<TIMESTAMP>/<TARGET>/
  session.json
  capture_contract.json
  train/{pick_policy,place_policy}/<TARGET>/episode_*.h5
  valid/{pick_policy,place_policy}/<TARGET>/episode_*.h5
  test/{pick_policy,place_policy}/<TARGET>/episode_*.h5
```

The panel shows saved Train / Valid / Test counts; `session.status.json` also
contains per-grid counts. Restart the panel and start a new recording to use
this layout. Existing sessions retain their original fixed split on resume.
Old recordings are not redistributed. Explicit CLI `--dataset-split train`,
`valid`, or `test` still assigns the entire session to that split.

See [Split allocation details](docs/DATASET_SPLITS.md) for worked examples,
partial-run behavior, resume, and the scope of the evaluation.

## After recording: DP + RF-DETR

Choose **Both: DP + detector** and **448** in the panel. The same raw sessions are exported into two independent training inputs; this does not merge the two models.

```mermaid
flowchart LR
    A["Raw sessions: native 448"] --> C["DP export: Lanczos to 224"]
    A --> D["Detection export: retain 448"]
    C --> E["Separate Pick / Place DP models"]
    D --> F["RF-DETR standalone detector"]
    F --> G["Held-out test mAP / mAR / F1"]
```

```powershell
# 1. Export both products after the collection has saved train, valid, and test episodes.
.\RUNME.ps1 -Mode export -Source "<RAW_COLLECTION>" -Output "<NEW_EXPORT_DIRECTORY>"

# 2. Install RF-DETR once in an isolated Python 3.11 environment.
.\RUNME.ps1 -Mode rfdetr-setup

# 3. Refuse malformed, non-448, or incomplete detector data.
.\RUNME.ps1 -Mode rfdetr-check -Dataset "<NEW_EXPORT_DIRECTORY>\detection"

# 4. Train RF-DETR Small, then evaluate the held-out test split.
.\RUNME.ps1 -Mode rfdetr-train `
  -Dataset "<NEW_EXPORT_DIRECTORY>\detection" `
  -Output "<NEW_RFDETR_RUN_DIRECTORY>" `
  -RFDetrModel small -Epochs 50 -BatchSize 4 -GradAccumSteps 4
```

The final checkpoint is `<NEW_RFDETR_RUN_DIRECTORY>\checkpoint_best_total.pth`; held-out results are saved in `p4_rfdetr_result.json`. Full instructions and GPU notes are in [Training](training/README.md).

## Cameras: raw recordings and model inputs

```mermaid
flowchart LR
    A["6 native 448 cameras"] --> B["Raw H5 without cropping"]
    B --> C["Detector: retain 448"]
    B --> D["Lanczos resize"]
    D --> E["DP: 224 x 224"]
    F["Native 224 option"] --> G["Raw and DP remain 224"]
```

| Camera | RGB dataset in H5 | Purpose |
| --- | --- | --- |
| Front | `observations/front_rgb` | Low frontal perspective covering the entire spawn grid |
| Wrist / grip | `observations/wrist_rgb` | Moving close-up of the grasp and nearby instruments |
| Top | `observations/cam_top_rgb` | Vertical overview covering the entire spawn grid |
| Left | `observations/cam_left_rgb` | Oblique view from the positive-Y side, focused on upper spawn cells |
| Right | `observations/cam_right_rgb` | Oblique view from the negative-Y side, focused on lower spawn cells |
| Tray | `observations/cam_tray_rgb` | Tight vertical close-up of the complete tray |

Front is positioned at `(1.10, -0.1924, 0.32)` m in the scene frame, with a
13-degree downward angle inspired by the low Perspective viewport reference.
Its square view retains the full spawn grid and lift envelope; it is not an
exact copy of a landscape viewport. Background and robot occlusions may remain.
Raw frames remain 448 × 448;
DP export remains 224 × 224.

![Directional camera framing: front, left, right, top, tray and wrist. Static preview at native 448; green grid is diagnostic only.](docs/media/camera_views.png)

Recorders save sensor frames in H5, without automatic episode, failure, or scene-audit PNGs.
Existing previews are not deleted. Restart the recorder process to use this behavior.

To create images on demand: **Control panel → Files & export → Export PNG previews from folder...**
Choose a source run/collection, filter **Pick / Place / Both**, and select the episode
files to inspect. Use **Middle frame** for a quick check, First/Last, or all frames with
an interval (`1` = every frame). Then choose a separate destination. All available cameras are exported at their
stored resolution, without cropping or resizing. RGB PNGs preserve recorded pixels;
semantic PNGs include both raw class IDs and a separate `semantic_color` visualization
using H5 class metadata; `semantic_legend.json` records the colors. Depth PNGs are 0–2 m
display previews, not metric training data. No GIFs or videos are generated.
The source H5 files remain unchanged; failed-attempt images cannot be recovered from
H5 because failed trajectories are not saved. Failure evidence JSON remains available.
Native 448 + DLAA provides the sharpest tested anti-aliased edges for the thin
instruments. A controlled identical-scene comparison also tested Off, FXAA,
TAA, and DLSS Quality. DLSS produced black camera frames and is rejected.
Anti-aliasing does not guarantee that a tiny object remains clear after the DP
export is reduced to 224.
Resume preserves the original session's camera layout; start a new session to use new framing.
Front, left, and right retain distinct oblique viewing directions. Front and top
each cover the entire spawn grid, including a 2 cm XY margin through 18 cm above
the table. Left/right provide overlapping closer side views. Tray has
its own tighter vertical view. A long rectangular work area cannot fill a square
image in both axes, so some surrounding table remains visible. Robot parts can still
cross a spawn view during manipulation because the arm physically operates above
the target; the complete robot is not the subject of any static view.

## Instrument appearance

| Instrument | Visual material used by the recorder |
| --- | --- |
| Scalpel | Neutral stainless steel, medium brushed finish |
| Scissor | Neutral stainless steel fallback for the unmaterialed source mesh |
| Love retractor | Slightly darker, rougher stainless steel |
| Kelly | Neutral stainless steel with controlled highlights |
| Scalpel type 2 | Warm-neutral stainless steel with controlled highlights |

These recorder-owned finishes are shared by targets, canonical objects, and all
duplicate table distractors through the same spawn factory. Their differences
are neutral rather than class colours, so a detector cannot classify from an
artificial colour code. They do not change geometry, collision, mass, semantic
IDs, instance masks, or trajectories. Materials improve surface contrast and
highlights; they cannot add pixels absent from a 224/448 render.

## Policy segments

```mermaid
flowchart LR
    A["OPEN_HOVER: not saved"] --> B["Pick: LOWER_PRE through LIFT_CLEAR"]
    B --> C["MOVE_TO_TARGET: not saved"]
    C --> D["Place: LOWER_PLACE through RETREAT"]
```

| Segment | Saved stages |
| --- | --- |
| Pick | LOWER_PRE, LOWER_GRASP, optional LOWER_EXTRA, CLOSE, LIFT_CLEAR |
| Place | LOWER_PLACE, OPEN, RETREAT |
| Preparation / transfer | Still executed by the controller, excluded from policy data |

## Choose a workflow

| Goal | Guide | Output |
| --- | --- | --- |
| Record / resume | [Recorder](docs/RECORDER.md) | H5, commits, coverage |
| Export / train | [Training](training/README.md) | Datasets and checkpoints |
| Run a model | [Inference](docs/INFERENCE.md) | Action predictions; controller integration required |
| Understand the modules | [Source](src/README.md) / [Environment](env/README.md) | Dependencies and configuration |

Runtime validation remains enabled. Recording success does not establish model
accuracy or deployment readiness; see the training and inference guides.

## Structure and publication

| Location | Contents |
| --- | --- |
| `src/`, `backends/`, `env/` | Recorder, panel, configuration |
| `training/` | Exporters, models, runtime |
| `scripts/`, `tests/` | CLI, maintained utilities, regression tests |
| `assets/` | Scene and instrument dependencies |
| `docs/` | Usage guides and pipeline illustration |
| `compat/` | Legacy flat import names; canonical code remains in the folders above |
| `datasets/`, `debug/`, `training/runs/` | Local output, not source for GitHub |

The root now contains only public launch and repository files. Compatibility
shims are grouped under `compat/`; edit the canonical source instead.
Do not publish raw H5, checkpoints, logs, or credentials. Run `python scripts/check_publish.py`; the scanner cannot guarantee that all secrets are detected.

**Integration branch: `angel/main`.** Develop changes on the appropriate functional branch and review them before merging.
The legacy `main` retains the pre-reorganization code baseline; documentation may receive maintenance updates.

## Linux Diffusion Policy training

[Current RF-DETR + target-relative DP release, checkpoints, results, and data requirements](docs/OUR_RFDETR_DP_RELEASE.md).

[Full-cycle RF-DETR B + trained Scissor Pick/Place launcher and model manifest](docs/FULL_CYCLE_INFERENCE.md).

Before erasing the original workstation, read [local data backup inventory](docs/LOCAL_DATA_BACKUP_REQUIRED.md). GitHub contains the selected models and code, but not the 405 GB raw datasets or full trial recordings.

For a dataset-only Hugging Face backup without videos or intermediate checkpoints, see [the HF upload guide](docs/HF_DATASET_BACKUP.md).

[DP training: batch 128, W&B, early stopping, resumable export and checkpoints](docs/DP_TRAINING_LINUX.md). Run `/home/user/NSTC/train-dp6.sh prepare`, then `train-dp6.sh both` to train Pick and Place sequentially on all five instruments. RF-DETR B is unchanged.

Closed-loop DP skill evaluation (FSM approach/transfer, learned Pick/Place): [protocol and commands](docs/DP_CLOSED_LOOP_EVALUATION.md). GUI rollout validation is pending completion of Place training.
