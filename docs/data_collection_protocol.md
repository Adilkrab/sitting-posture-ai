# Data Collection Protocol

Everyone follows the same protocol so data from different participants is comparable.

## Consent & privacy

- Get written consent from every participant before recording. Store consent forms **outside** this repository.
- Use anonymous IDs (`P01`, `P02`, …). Never put names in file names or commits.
- **Images are never committed** — `data/` is git-ignored. Share raw images through the team's shared drive only.

## Folder structure

```
data/raw/<participant_id>/<label>/<condition>_<timestamp>.jpg
e.g.  data/raw/P03/slouched/dim_side_20261208-141502-123.jpg
```

The capture tool (`scripts/collect_data.py`) writes this structure automatically.

## Labels

| Label | Description |
|-------|-------------|
| `upright` | Back straight, shoulders level, ears above shoulders, feet flat |
| `slouched` | Rounded upper back, shoulders rolled forward, trunk flexed |
| `forward_head` | Head/neck protruding forward of the shoulders ("text neck") |
| `lean_left` | Trunk tilted towards the left |
| `lean_right` | Trunk tilted towards the right |
| `lean_back` | Reclined, trunk behind the hips |

## Conditions

Record each label under every condition combination. Use the condition tag in the file name.

| Factor | Values (tag) |
|--------|--------------|
| Lighting | `bright`, `dim` |
| Camera angle | `front`, `side`, `diag` (45°) |
| Extras (optional) | `jacket`, `glasses`, `cluttered` background |

Condition tag format: `<lighting>_<angle>[_<extra>]` → e.g. `bright_front`, `dim_diag_jacket`.

## Targets

- **≥ 30 images per label per condition per participant** (vary small movements between shots).
- Upper body (head to hips) must be visible; camera at roughly desk height, 1–1.5 m away.
- Log each session in the team's collection sheet: participant, date, conditions, number of images, notes.

## Quality check

After each session run `python scripts/build_index.py` and check the printed per-participant / per-label counts. Delete blurred frames or frames where the person is out of view.
