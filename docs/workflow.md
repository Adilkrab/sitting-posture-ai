# Git Workflow

## Branches

- `main` — always runnable. Protected: changes only through Pull Requests.
- Feature branches: `<area>/<short-description>`, e.g.
  - `mediapipe/angle-features`
  - `mobilenet/finetune`
  - `features/pca-fusion`
  - `model-a/hparam-search`
  - `app/recommendations`
  - `report/methodology`

## Day-to-day

```bash
git checkout main && git pull
git checkout -b mediapipe/angle-features
# ... work, commit small logical steps ...
git push -u origin mediapipe/angle-features
# open a Pull Request on GitHub, request a review from at least one teammate
```

## Rules

1. One task = one GitHub Issue = one branch = one PR. Link the issue in the PR (`Closes #12`).
2. CI (lint + tests) must pass before merging.
3. **Never commit** images, videos, trained weights or consent forms. They are git-ignored; share via the team drive.
4. Record experiment results (config used, metrics) in the PR description or `reports/experiments.md`.
5. Change shared settings (labels, paths, seeds) only in `configs/default.yaml` and mention it in the PR.

## Project board

Use the GitHub Project board with columns **Backlog → In progress → Review → Done**. Create one issue per task from the *Task* issue template.
