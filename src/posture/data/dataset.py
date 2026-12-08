"""Build an index (CSV) of all labelled images in data/raw."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def parse_condition(filename: str) -> str:
    """`dim_side_20261208-141502-123.jpg` -> `dim_side`."""
    stem = Path(filename).stem
    parts = stem.split("_")
    return "_".join(parts[:-1]) if len(parts) > 1 else "unknown"


def build_index(raw_dir: str | Path, labels: list[str]) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(raw_dir).glob("*/*/*")):
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        participant, label = path.parts[-3], path.parts[-2]
        if label not in labels:
            continue
        condition = parse_condition(path.name)
        lighting, _, rest = condition.partition("_")
        rows.append({
            "path": str(path),
            "participant": participant,
            "label": label,
            "label_id": labels.index(label),
            "condition": condition,
            "lighting": lighting,
            "angle": rest.split("_")[0] if rest else "unknown",
        })
    return pd.DataFrame(rows)


def summarize(index: pd.DataFrame) -> pd.DataFrame:
    return index.pivot_table(index="participant", columns="label", values="path",
                             aggfunc="count", fill_value=0)
