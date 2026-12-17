# Isaac Lab compatibility changes used on the workstation

`local_changes.patch` captures the uncommitted changes in `IsaacLab-compat6` on 2026-12-17, relative to official Isaac Lab commit `37ddf626871758333d6ed89cf64ad702aef127d0` (v2.3.2). It includes local Isaac Sim 6 compatibility edits to Kit apps, articulation, camera/sensor, simulation and package setup files. The complete 26 GB Python environment and NVIDIA binaries are not in this repository.

Reconstruct the source with the official Isaac Lab repository at that commit, then apply:

```bash
git apply /path/to/NSTC-Surgical-Instrument-Pick-Place/patches/isaaclab6/local_changes.patch
```

The requirements snapshots in `environment/` are an inventory of the working PC, not a guaranteed cross-machine installer. Some editable entries refer to the original local Isaac Lab checkout; install those packages from the reconstructed source.
