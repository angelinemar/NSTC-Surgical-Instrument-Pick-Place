#!/usr/bin/env bash
# Resumable copy of workstation-only data. Never deletes source files.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
workspace="${NSTC_WORKSPACE_ROOT:-}"
if [[ -z "$workspace" ]]; then
    for candidate in "$repo/.." "$repo/../.." "$repo/../../.."; do
        if [[ -d "$candidate/datasets" && -d "$candidate/competition_report" ]]; then
            workspace="$(cd -- "$candidate" && pwd)"
            break
        fi
    done
fi
if [[ -z "$workspace" ]]; then echo 'Set NSTC_WORKSPACE_ROOT.' >&2; exit 1; fi
if [[ $# -ne 1 ]]; then echo "Usage: $0 /path/to/backup/destination" >&2; exit 2; fi
destination="$(realpath -m -- "$1")"
if [[ "$destination" == "$workspace" || "$destination" == "$workspace"/* ]]; then
    echo 'Backup destination must be outside the NSTC workspace.' >&2
    exit 2
fi
mkdir -p -- "$destination/NSTC-backup"
cd -- "$workspace"
for item in datasets competition_report versions/6.0 IsaacLab IsaacLab-compat6 \
            .venv-isaacsim6 .venv-dp .tools NSTC-Surgical-Instrument-Pick-Place; do
    echo "Copying $item to $destination/NSTC-backup/"
    rsync -aH --relative --partial --append-verify --info=progress2 \
        "$item" "$destination/NSTC-backup/"
done
find "$destination/NSTC-backup" -type f -printf '%P\t%s\n' | sort > "$destination/NSTC-backup/FILE_LIST.tsv"
verify="$destination/NSTC-backup/VERIFY_DIFFS.txt"
: > "$verify"
for item in datasets competition_report versions/6.0 IsaacLab IsaacLab-compat6 \
            .venv-isaacsim6 .venv-dp .tools NSTC-Surgical-Instrument-Pick-Place; do
    rsync -aHn --checksum --relative --out-format='%i %n' \
        "$item" "$destination/NSTC-backup/" >> "$verify"
done
if [[ -s "$verify" ]]; then
    echo "Backup verification found differences: $verify" >&2
    exit 1
fi
echo "Copy and checksum verification passed: $destination/NSTC-backup/"
