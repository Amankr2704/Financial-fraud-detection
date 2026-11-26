# Reproducibility declaration

The project records the dataset fingerprint, preprocessing, fixed seeds, splits, model settings, checkpoints, validation metrics and selected-model test metrics. The notebooks were executed on Windows 64-bit with Python 3.15.2 and the package versions pinned in `requirements.txt`. A fresh Python 3.15.2 environment on the same Windows machine successfully installed the pinned dependencies and passed checkpoint-loading and saved-metrics smoke checks. This is **not a claim of a full retraining on an independent machine**; that check has not yet been performed. Floating-point results, running times and model files may differ across hardware or library versions.

## Data and environment

1. Obtain [PaySim from Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1), then place the extracted CSV at `data/raw/PS_20174392719_1491204439457_log.csv`. The CSV is excluded from Git. Its expected SHA-256 is `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b`.
2. Use 64-bit Python 3.15.2 on Windows. On this computer, from the project folder in PowerShell, create an environment if needed and install dependencies:

   ```powershell
   & "$env:LOCALAPPDATA\Python\pythoncore-3.15-64\python.exe" -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

   If `.venv` already exists, do not recreate it unnecessarily. On another machine, use the path to its Python 3.15.2 executable. The evaluated training used CPU; the source machine had approximately 15.3 GiB RAM. Full-data operations take several minutes and require sufficient memory and disk space.
3. Open the project folder in VS Code. Install the Python and Jupyter extensions if required, and select the `.venv` kernel for each notebook.

## Reproduce the work

Run data setup and EDA (01–02), original model baselines (03–06), sampled KNN (07), ANN (08), robustness/ablation checks (10), and finally the model comparison (09). Run notebook 10 before 09 because 09 loads its documented full-feature XGBoost refit and matching preprocessor. Use **Run All** for each. Training overwrites its generated checkpoints. The KNN checkpoint stores 50,000 transformed synthetic training rows; it is roughly 1.7 MB, and is a model checkpoint, not the raw dataset.

Notebook 09 reconstructs the two-stage stratified 70/15/15 split with seed 42 and verifies compatible checkpoints. It compares all seven models on the full validation partition. KNN was trained on a 50,000-row stratified subset; each Random Forest tree used a 10% bootstrap sample of the training pool. The ANN used five full-training epochs with class weighting and selected its epoch by validation AP. Model selection is highest validation average precision; the decision threshold maximizes F1 on validation. The selected checkpoint is then scored on the random test partition. This is an exploratory repeated evaluation because the same random test data was previously scored using a different booster and overlaps the chronological protocol. Validation-selected F1 is optimistic.

Notebook 10 independently refits a full-feature XGBoost control and two feature ablations on the random training split, then fits a separate chronological model using hours 1–480 for training, 481–600 for threshold selection and 601–744 for late evaluation. The chronological and random partitions overlap; they are different protocols on the same data, not independent external datasets. Earlier EDA summarized the complete dataset, including the random test rows. The random split is neither temporal nor account-disjoint. PaySim is synthetic, and results are not evidence of real-world deployment performance.

## XGBoost provenance limitation

Notebook 09 uses the full-feature XGBoost refit created and documented in notebook 10, together with its matching fitted preprocessor. The previously supplied native booster yielded validation AP 0.8482, while cached notebook 06 output showed 0.7823; the reason for that mismatch and the native booster's provenance remain uncertain. Its earlier test evaluation is preserved in `results/metrics/09_previous_native_exploration.json`. The refit matches the earlier cached validation output approximately. The same random test partition was scored again and overlaps the separate chronological protocol, so neither result is a pristine blind or independent external test. `scripts/rebuild_xgboost_pipeline.py` packages the documented refit and its preprocessor in a local joblib checkpoint after validating its saved validation AP.

## Outputs and checkpoint safety

- `results/metrics/09_validation_all_models.csv` and `09_reserved_test_selected_model.csv`: measured results.
- `results/metrics/09_experiment_summary.json`: selected model, threshold, environment and limitations. `09_previous_native_exploration.json` preserves the prior exploratory result.
- `results/metrics/10_feature_ablation_validation.csv`, `10_chronological_results.csv` and `10_robustness_details.json`: diagnostic results.
- `results/figures/`: precision–recall, test confusion matrix and robustness graphics.
- `models/`: checkpoint files. ANN weights are separate from preprocessing; XGBoost `.ubj` files require their matching preprocessors. Never load an untrusted joblib file; it can execute code.

## Verify saved artifacts

From the repository root, run:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts\smoke_check.py
.\.venv\Scripts\python.exe scripts\verify_results.py
```

The smoke check loads the trusted checkpoints and scores 1,024 synthetic input rows; it also verifies that the native and rebuilt XGBoost predictions agree. It is not a performance test. The results check verifies that the saved confusion counts, derived metrics, selection rule and thresholds are internally consistent. These checks do not replace a full retraining on an independent machine.

## Commit hashes and timestamps

`reproducibility/commit_history.txt` is a snapshot of local Git history made before the current uncommitted project additions. After committing, run `python scripts/export_reproducibility.py` from the project folder to refresh the history and artifact manifest. The snapshot cannot include a commit made after the snapshot itself; use this command to inspect the live, complete history at any time:

```powershell
git log --all --date=iso-strict --pretty=format:"%H | %aI | %an | %s"
```

`reproducibility/manifest.json` fingerprints the local dataset, checkpoints and results as of the snapshot and records whether the working tree was dirty. Hashes identify files; they do not prove that training has been independently reproduced.
