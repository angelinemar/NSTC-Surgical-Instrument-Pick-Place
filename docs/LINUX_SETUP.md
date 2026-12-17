# Local Linux workstation setup

Workspace: `/home/user/NSTC`. Installed on 2026-10-10 (Asia/Taipei).

## Launch

```bash
cd /home/user/NSTC/NSTC-Surgical-Instrument-Pick-Place
./scripts/launchers/run_linux6.sh check
./scripts/launchers/run_linux6.sh panel
```

The shortcut `/home/user/NSTC/start-panel.sh` opens the panel with Sim 6.
`/home/user/NSTC/start-isaacsim6.sh` opens the standalone simulator.
The panel uses `P4_ISAAC_PYTHON` for recorder and export subprocesses; the launcher
sets it to the local Isaac Sim environment. Folder buttons use `xdg-open` on Linux.

## Environments

| Workflow | Python |
| --- | --- |
| Original Isaac Sim 5.1 / Isaac Lab v2.3.2 (renderer blocked on driver 595) | `/home/user/NSTC/.venv-isaacsim/bin/python` |
| Isaac Sim 6.0.1 / local Lab 2 port, recorder, panel, export | `/home/user/NSTC/.venv-isaacsim6/bin/python` |
| Diffusion Policy training/inference | `/home/user/NSTC/.venv-dp/bin/python` |
| RF-DETR 1.11.0 | `<project>/.venv-rfdetr/bin/python` |

The original Sim 5.1, DP, and RF-DETR environments use Python 3.11.17 and
PyTorch 2.7.0 with CUDA 12.6. Sim 6 uses Python 3.12.15 and Torch 2.11.0/CUDA 13. A separate system
CUDA toolkit is not needed for the tested workflows. The original Isaac Lab checkout is
`/home/user/NSTC/IsaacLab`; Sim 6 uses `/home/user/NSTC/IsaacLab-compat6`; DP uses `/home/user/NSTC/robomimic` at commit
`d309eaecc18acf4152a830a895a6984b8ac71b05`. Keep these editable source folders.
Do not mix the environments: robomimic's transformers/diffusers pins differ from
Isaac Lab and RF-DETR.

Isaac Lab's local `source/isaaclab/setup.py` pins Starlette 0.45.3 instead of
0.49.1 to match Isaac Sim 5.1's required FastAPI 0.115.7. That original 5.1 checkout has only dependency metadata changes. Build isolation uses `setuptools<81` for flatdict.
IPython is pinned below 9 to preserve Isaac Sim's psutil 5.9.8 dependency.

Ubuntu 26.04 no longer provides the libxml2 ABI used by Isaac Sim 5.1. Official
Ubuntu 24.04 libxml2 and ICU74 packages were extracted under
`/home/user/NSTC/.tools/compat`, and the launcher adds that directory to
`LD_LIBRARY_PATH`. System libraries were not replaced.

## Verification

- Panel created and rendered successfully under both simulator Python environments.
- Structure check and all five recorder dry-runs pass.
- 81 tests and 53 subtests pass. The `tests/legacy` directory was excluded.
  `test_baseline_finalization.py` and `test_benchmark_accounting.py` cannot collect
  because their imports refer to unpublished `debug/validation/approach_matrix`
  scripts. These were also excluded, not treated as passing.
- RF-DETR Nano synthetic GPU forward/backward passes.
- DP synthetic GPU optimizer step and inference pass with six 224x224 views;
  action output is `(1,16,8)` and semantic output `(1,6,224,224)`.
- Package consistency checks pass in all four environments.
- **Isaac Sim 5.1 startup is blocked** by a crash in `librtx.scenedb.plugin.so`
  on NVIDIA 595.99.02. Retesting after supplying libxml2 removes the missing-library
  errors, but the 5.1 renderer crash remains. Use the Sim 6 launcher below.
  Synthetic model checks do not establish trained-model accuracy.

NVIDIA confirms the same 595-series crash on an RTX 4090:
https://github.com/isaac-sim/IsaacSim/discussions/648
Isaac Sim 5.1 officially lists Ubuntu 22.04/24.04, not this machine's Ubuntu 26.04:
https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html

## Isaac Sim 6 with NVIDIA driver 595

The driver downgrade proposal was declined. Do not run the old driver-change
command. No driver or boot configuration changes are authorized for the current
approach. Isaac Sim **6.0.1.0** is installed in `.venv-isaacsim6` (Python 3.12.15,
PyTorch 2.11.0/CUDA 13). Its renderer startup test passes with the existing
595.99.02 driver; see `../logs/isaacsim6-smoke.log`.

The repository uses Isaac Lab 2's Torch API and wxyz quaternions. Lab 3's Warp
API is not a drop-in replacement. The Sim 6 environment currently uses an
**experimental local port of Lab 2.3.2** from `../IsaacLab-compat6`, not Lab 3.
The separate `../IsaacLab3` checkout is retained for reference. This is not an
officially supported Sim/Lab pair. Package dependency checks pass, but that does
not establish runtime compatibility. Changes are saved in
`../setup/isaaclab-sim6-compat.patch` and versions in
`../setup/isaacsim6-installed.txt`.

The Sim 6 recorder launcher is `./scripts/launchers/run_linux6.sh`. Robot and
instrument loading, physics settling, RGB, depth, and semantic auditing have
passed for all five instrument scene backends (scalpel, scissor, love retractor,
kelly, and scalpel type 2). See `../logs/linux6-scene-scalpel-v23.log` and
`../setup/isaacsim6-audit-results.json`. The legacy Lab Fabric view
was overwriting static camera render transforms. The port now reads camera
poses from the native Fabric hierarchy without rewriting it. Camera preview
PNGs are saved on explicit `--scene-audit-only` runs.
A complete scalpel pick/place recording passes: 470 motion steps, with 135
pick samples and 91 place samples saved as two checksummed H5 files (native
448x448, six cameras). The small test scene used four distractors and requested
both detection and DP consumers. The run's completion manifest and H5 schema
checker both pass; malformed stage metadata is still rejected by the checker.

Artifacts: `debug/linux6_record_scalpel_v2/train/{pick_policy,place_policy}/scalpel/episode_000000.h5`.
Logs: `../logs/linux6-record-scalpel-v2.log`, `../logs/isaacsim6-h5-check.log`.
The full GUI application also starts and closes normally (`../logs/isaacsim6-gui-smoke.log`).

This validates one complete scalpel episode and scene/camera startup for all
five backends. It does not establish grasp success rates for every instrument.
End-to-end collection export and trained-model accuracy are not validated:
export requires completed panel sessions covering train, valid, and test; this
single CLI smoke recording is not a complete training collection. DP and RF-DETR
have passed synthetic GPU checks. Ubuntu 26.04 and this local Sim/Lab pairing
are outside the official compatibility matrix; preserve this environment and
validate your intended collection settings before large runs.

The original Sim 5.1 environment and `run_linux.sh` launcher remain available.
The Sim 6 launcher selects `verified-exit` shutdown: committed recordings must
pass checksum/completion checks before bypassing native Kit cleanup. A failed
run may still hang during native cleanup; use the panel Stop control or a timeout
when running unattended diagnostics. Driver and boot configuration are unchanged.

To repeat a scene audit, use a **new output folder**:

```bash
./scripts/launchers/run_linux6.sh record --object scalpel --scene-audit-only \
  --headless --out_dir debug/linux_scene_audit --camera-size 448
```

Validate complete pick/place recordings for your chosen configuration before
bulk collection. Export and real training require actual completed recordings:

```bash
./scripts/launchers/run_linux6.sh export --source <RAW_COLLECTION> --output <NEW_EXPORT> --purpose both
./scripts/launchers/run_linux6.sh train --dataset <NEW_EXPORT>/dp --output training/runs/pick_smoke \
  --skill pick --device cuda --steps 3 --batch-size 1 --smoke
./scripts/launchers/run_linux6.sh rfdetr --dataset <NEW_EXPORT>/detection --check-only
```

Replace angle-bracket placeholders. Use `dp-python` for DP inference scripts,
`python` for simulator scripts, and `sim` to open the full Isaac Sim application.
Package snapshots and test logs live in `/home/user/NSTC/setup` and `../logs`.
