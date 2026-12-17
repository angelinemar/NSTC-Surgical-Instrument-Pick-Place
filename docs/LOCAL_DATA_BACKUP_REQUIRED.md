# Data still on the workstation — do not erase yet

The GitHub release contains the runnable project code, Isaac Lab compatibility patch, 17 selected trained checkpoints, model metadata, and compact evaluation results. It does **not** contain the raw datasets, full trial videos, training run folders, complete competition report archive, or Python/Isaac Sim installations. Those are needed to reproduce training and inspect every trial.

Inventory measured on 2026-12-17 (rounded `du` sizes):

| Local path under `/home/user/NSTC` | Approximate size | Purpose |
|---|---:|---|
| `datasets/DP datasets/` | 180 GB | Expert H5 episodes, including 33 GB new Scissor free Place demonstrations. Required to retrain DP. |
| `datasets/Object datasets/` | 72 GB | Synthetic/DP-camera images, masks, annotations and RF-DETR training/evaluation data. Required to retrain and audit detection. |
| `datasets/DP_training/` | 93 GB | Training run history, intermediate checkpoints and logs. Selected final weights are in Git LFS. |
| `datasets/DP_evaluation/` | 62 GB | Full trial traces, GIF/MP4 evidence and evaluation runs. Compact final summary is in `docs/results/`. |
| `competition_report/` | 7.2 GB | Editable reports, presentations, figures and export history. |
| `.venv-isaacsim6/`, `.venv-dp/`, main-checkout `.venv-rfdetr/`, `.tools/` | About 49 GB | Installed runtimes; package snapshots are in `environment/`, but the binaries are not in Git. |

The whole `datasets/` tree is about **405 GB**. Git LFS files in this branch total about 574 MB of working checkpoint data; they do not replace the datasets. The packaged full-cycle launcher still requires the local Isaac Sim 6 workspace and some recorded DP data. The released checkpoint can run inference without retraining, but training from scratch and complete evidence review require these folders.

Before deleting this PC, copy these folders to a separate drive, cloud bucket, or NAS with at least roughly 470 GB available. Use `scripts/launchers/backup_workspace_data.sh /mounted/backup/path` after attaching a destination. The script includes the installed environments and the original checkout, copies without deleting source, can resume, and writes a file list. Verify the destination before erasing the PC. The NVIDIA system driver and system packages are outside this workspace; those still require reinstallation on a new PC.

If full trial videos and training run history are intentionally disposable, see [the Hugging Face dataset-only plan](HF_DATASET_BACKUP.md). It preserves the core source demonstrations and detector datasets, but **does not** preserve those videos, old checkpoints, or editable report/presentation files. It has not yet been uploaded or verified.
