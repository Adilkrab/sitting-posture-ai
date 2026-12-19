"""Validation and safe file writes shared by recording and video evaluation."""
import csv
import os
import tempfile
from pathlib import Path

import pandas as pd

CLASSES = ("good", "side_lean", "slouching", "slumping")


def read_manifest(path):
    """Validate schema and rows without requiring unselected clips to exist."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Video manifest not found: {path}")
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            columns = next(reader, [])
            if len(columns) != len(set(columns)) or not {"video_path", "label"}.issubset(columns):
                raise ValueError(f"Manifest must have unique video_path and label columns: {path}")
            rows = []
            for row in reader:
                if not row:
                    continue
                if len(row) != len(columns):
                    raise ValueError(f"Manifest row {reader.line_num} has incorrect column count: {path}")
                rows.append(row)
    except csv.Error as exc:
        raise ValueError(f"Malformed video manifest: {path}") from exc
    manifest = pd.DataFrame(rows, columns=columns)
    if manifest.empty:
        raise ValueError(f"Manifest has no clips: {path}")
    manifest["video_path"] = manifest.video_path.str.strip()
    manifest["label"] = manifest.label.str.strip()
    if manifest.video_path.eq("").any():
        raise ValueError("Manifest contains an empty video_path")
    if not manifest.label.isin((*CLASSES, "")).all():
        raise ValueError(f"Invalid manifest label; expected one of {CLASSES} or blank")
    stems = manifest.video_path.map(lambda value: Path(value.replace("\\", "/")).stem)
    if not stems.str.casefold().is_unique:
        raise ValueError("Duplicate video filenames in manifest")
    return manifest.set_index(stems, drop=False)


def select_videos(manifest_csv, clips=None):
    """Resolve all selected paths before evaluation begins (including Windows files)."""
    manifest = read_manifest(manifest_csv)
    if clips is not None:
        if not clips or len(clips) != len(set(clips)):
            raise ValueError("Requested clips must be nonempty and unique")
        missing = [clip for clip in clips if clip not in manifest.index]
        if missing:
            raise ValueError("Missing requested clips in manifest: " + ", ".join(missing))
        manifest = manifest.loc[clips].copy()
    folder = Path(manifest_csv).resolve().parent
    resolved = []
    for path in manifest.video_path:
        portable = Path(path.replace("\\", "/"))
        candidates = (folder / portable, folder / portable.name, portable)
        match = next((p for p in candidates if p.is_file()), None)
        if match is None:
            raise FileNotFoundError(f"Video not found: {path} (manifest: {manifest_csv})")
        resolved.append(str(match.resolve()))
    return manifest.assign(video_path=resolved)


def temporary_peer(path):
    """A temporary sibling, retaining the suffix needed by the video codec."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}-",
                                     suffix=path.suffix, delete=False) as stream:
        return Path(stream.name)


def atomic_csv(frame, path):
    """Replace a CSV only after writing successfully; remove failed temporary writes."""
    path = Path(path)
    temp = temporary_peer(path)
    try:
        frame.to_csv(temp, index=False)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
