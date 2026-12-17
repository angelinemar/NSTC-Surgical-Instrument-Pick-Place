# Dataset backup to Hugging Face

The GitHub branch stores code and selected checkpoints. The **raw training datasets are still local**. This script packages the five original DP demonstration classes, the new Scissor free-Place episodes, synthetic detection captures/COCO annotations, and the DP-camera detection evaluation dataset. It excludes videos, intermediate checkpoints, and scratch/evaluation folders. The source folders total roughly 215 GB before tar dereferences absolute symlinks, so allow extra staging space.

The workstation is **not authenticated to Hugging Face** as of 2026-12-18. No dataset has been uploaded yet. Choose a dataset repository and visibility, then log in locally with write access. Do not send an access token in chat.

```bash
cd /home/user/NSTC/worktrees/rfdetr-dp-current
/home/user/NSTC/.venv-isaacsim6/bin/hf auth login
/home/user/NSTC/.venv-isaacsim6/bin/python scripts/launchers/hf_dataset_backup.py plan
/home/user/NSTC/.venv-isaacsim6/bin/python scripts/launchers/hf_dataset_backup.py stage
/home/user/NSTC/.venv-isaacsim6/bin/python scripts/launchers/hf_dataset_backup.py upload --repo-id USERNAME/nstc-surgical-instrument-datasets
```

The default visibility is **private**. `--public` must be added for a public repo. The uploader is resumable; rerun `upload` after a connection failure. `ARCHIVE_MANIFEST.json` records byte sizes and SHA-256 hashes. Verify all archives in the remote repo before erasing this PC. A new PC can restore them with `tar -xf archive.tar` from the NSTC workspace root.

Hugging Face currently states that a free account includes **100 GB private storage**. This dataset exceeds that, so a private upload may require an account upgrade or a different storage destination. Public storage is best effort and large datasets should provide a useful dataset card; uploading to a public repo exposes the episodes and images to others. See the [official storage policy](https://huggingface.co/docs/hub/storage-limits) and [large-folder upload guide](https://huggingface.co/docs/huggingface_hub/guides/cli#hf-upload-large-folder).
