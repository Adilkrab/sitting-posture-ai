# Notebooks

Use notebooks for exploration only (EDA, error analysis, figures for the report). Reusable code
belongs in `src/posture/` so scripts and the app can import it.

Naming: `<nn>_<owner-initials>_<topic>.ipynb`, e.g. `01_ab_dataset_eda.ipynb`.
Clear outputs that contain participant images before committing.

Suggested notebooks:
- `01_dataset_eda` – images per participant / label / condition, class balance
- `02_mediapipe_features` – feature distributions per posture, landmark detection failure rate
- `03_mobilenet_embeddings` – PCA explained variance, t-SNE of embeddings by label
- `04_error_analysis` – misclassified examples for Model A vs Model B
