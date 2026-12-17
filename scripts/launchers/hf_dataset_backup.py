#!/usr/bin/env python3
"""Stage reproducible dataset archives and upload them to a HF dataset repo.

Run with the Isaac Sim 6 venv's Python, which has huggingface_hub.upload_large_folder.
No source files are deleted. Archives intentionally exclude training checkpoints,
evaluation videos, and transient smoke runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path


WORKSPACE = Path(os.environ.get("NSTC_WORKSPACE_ROOT", "/home/user/NSTC")).resolve()
STAGING = WORKSPACE / "hf_dataset_staging"
SOURCES = {
    **{
        f"dp_original_{name}": f"datasets/DP datasets/NSTC/DP datasets/{name}"
        for name in ("scalpel", "scissor", "love_retractor", "kelly", "scalpel_type2")
    },
    "dp_scissor_free_place_v2": "datasets/DP datasets/NSTC/DP_scissor_free_place_v2",
    "detection_synthetic_captures": "datasets/Object datasets/trials/trial_02_rfdetr_seg_hemisphere768/captures",
    "detection_synthetic_coco": "datasets/Object datasets/trials/trial_02_rfdetr_seg_hemisphere768/dataset",
    "detection_dp_camera_coco": "datasets/Object datasets/trials/trial_02_rfdetr_seg_hemisphere768/dataset_dp_validation",
    "detection_mixed_coco": "datasets/Object datasets/trials/trial_03C_rfdetr_seg_syn_dp_balanced/dataset",
    "detection_legacy_bbox_coco": "datasets/Object datasets/rfdetr_static_500_scene_split",
}


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def manifest_path() -> Path:
    return STAGING / "ARCHIVE_MANIFEST.json"


def load_manifest() -> dict:
    path = manifest_path()
    return json.loads(path.read_text()) if path.exists() else {"format": "nstc_dataset_archives_v1", "archives": {}}


def save_manifest(data: dict) -> None:
    path = manifest_path()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def stage() -> None:
    STAGING.mkdir(exist_ok=True)
    data = load_manifest()
    for label, relative in SOURCES.items():
        source = WORKSPACE / relative
        if not source.is_dir():
            raise FileNotFoundError(source)
        archive = STAGING / f"{label}.tar"
        record = data["archives"].get(archive.name)
        if record and archive.is_file() and archive.stat().st_size == record["size_bytes"] and digest(archive) == record["sha256"]:
            print(f"Already staged: {archive.name}", flush=True)
            continue
        tmp = archive.with_suffix(".tar.partial")
        tmp.unlink(missing_ok=True)
        print(f"Archiving: {relative}", flush=True)
        # Absolute source symlinks would break on another PC. Store their actual
        # contents so every archive can be restored independently.
        subprocess.run(["tar", "--dereference", "-C", str(WORKSPACE), "-cf", str(tmp), relative], check=True)
        tmp.replace(archive)
        data["archives"][archive.name] = {"source": relative, "size_bytes": archive.stat().st_size, "sha256": digest(archive)}
        save_manifest(data)
    card = STAGING / "README.md"
    card.write_text(
        "---\nlicense: other\nlanguage: [en]\ntags: [robotics, surgical-instruments, isaac-sim, synthetic-data]\n---\n"
        "# NSTC surgical instrument datasets\n\n"
        "Archives of synthetic detection data and robot demonstration episodes. "
        "See `ARCHIVE_MANIFEST.json` for paths, byte sizes and SHA-256 checksums. "
        "These archives are simulation research data, not clinical images. "
        "Training checkpoints, evaluation videos and scratch runs are excluded. "
        "Extract from the workspace root with `tar -xf NAME.tar`; paths are relative to that root.\n"
    )
    print(f"Staging complete: {STAGING}", flush=True)


def upload(repo_id: str, private: bool) -> None:
    from huggingface_hub import HfApi, get_token

    if not get_token():
        raise SystemExit("Hugging Face login missing. Run `hf auth login` locally; never paste a token here.")
    data = load_manifest()
    if set(data["archives"]) != {f"{name}.tar" for name in SOURCES}:
        raise SystemExit("Stage all archives first: run this script with `stage`.")
    for name, record in data["archives"].items():
        path = STAGING / name
        if not path.is_file() or path.stat().st_size != record["size_bytes"] or digest(path) != record["sha256"]:
            raise SystemExit(f"Archive failed local verification: {path}")
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    info = api.repo_info(repo_id=repo_id, repo_type="dataset")
    if bool(info.private) != private:
        raise SystemExit("Existing HF repo visibility differs from requested visibility; refusing to upload.")
    api.upload_large_folder(repo_id=repo_id, folder_path=str(STAGING), repo_type="dataset", private=private)
    print(f"Upload finished: https://huggingface.co/datasets/{repo_id}", flush=True)
    print("Verify every archive on the remote before deleting local data.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "stage", "upload"))
    parser.add_argument("--repo-id", help="HF account-or-org/dataset-name, required for upload")
    parser.add_argument("--public", action="store_true", help="Make the dataset public; default is private")
    args = parser.parse_args()
    if args.command == "plan":
        for label, source in SOURCES.items():
            print(f"{label}.tar <- {source}")
        return
    if args.command == "stage":
        stage()
        return
    if not args.repo_id:
        parser.error("--repo-id is required for upload")
    upload(args.repo_id, not args.public)


if __name__ == "__main__":
    main()
