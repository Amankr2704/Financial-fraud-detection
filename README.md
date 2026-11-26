# Financial Fraud Detection Using Machine Learning and Deep Learning

A notebook-first project using the synthetic PaySim dataset. The planned work compares six machine learning models and an artificial neural network, emphasizing fraud detection under severe class imbalance. The six machine-learning models and a PyTorch neural network have been compared on the same validation partition. A validation selection rule chooses one model for an exploratory test evaluation; additional feature ablations and a chronological stress test are included.

## Current results

The following are saved validation results. Precision and recall use thresholds selected on the same validation set and are optimistic. KNN was trained on 50,000 sampled rows; other models have different computational settings.

| Model | Average precision | Precision | Recall |
| --- | ---: | ---: | ---: |
| XGBoost | 0.782 | 83.4% | 68.9% |
| Random Forest | 0.653 | 82.3% | 51.0% |
| Decision tree | 0.628 | 77.2% | 55.8% |
| PyTorch ANN | 0.383 | 49.5% | 35.7% |
| K-nearest neighbors | 0.221 | 40.7% | 23.6% |
| Logistic regression | 0.178 | 24.2% | 23.5% |
| Gaussian Naive Bayes | 0.003 | 0.3% | 100.0% |

The validation rule selected **XGBoost**. On the random test partition it achieved AP 0.756, precision 82.9%, recall 65.6%, and F1 0.732 (167 false alerts and 424 missed frauds). This is an exploratory evaluation: earlier EDA examined the full dataset, the same test partition was previously scored using a different booster, and some rows overlap the chronological evaluation. PaySim is synthetic and neither protocol is an independent external evaluation.

## Working demo

The local demo loads the documented XGBoost refit, its fitted preprocessor and the validation-selected threshold. It scores one entered transaction without retraining, modifying checkpoints or requiring the dataset CSV. From the project folder in the VS Code PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe demo\app.py
```

Open **http://127.0.0.1:8765** in a browser. Use the lower-score and higher-score examples, or enter transaction type, simulation step, amount and both pre-transaction balances. Click **Evaluate transaction**. The interface shows the model score and whether it crosses the selected threshold; a flag is not proof of fraud. Stop the server with **Ctrl+C** in its terminal. If the port is already in use, run `.\.venv\Scripts\python.exe demo\app.py --port 8766` and open `http://127.0.0.1:8766`.

Install the pinned requirements and keep the trusted `models/robustness/full_features.ubj`, matching preprocessor, and `results/metrics/09_experiment_summary.json` and `10_robustness_details.json` together. Verify startup without a browser using `.\.venv\Scripts\python.exe demo\app.py --check`. Inputs are handled locally and are not saved. This is a synthetic-data research demo, not a real fraud decision system; scores have not been checked for calibration.

## Project structure

- `data/raw/` - original PaySim CSV, excluded from Git.
- `data/processed/` - locally generated data, excluded from Git.
- `notebooks/01_data_setup.ipynb` - dataset setup and initial checks.
- `notebooks/02_exploratory_analysis.ipynb` - exploratory analysis.
- `notebooks/03_logistic_regression_baseline.ipynb` - fixed split, baseline training and validation.
- `notebooks/04_model_comparison.ipynb` - class-weighting ablation and decision-tree comparison on the same split.
- `notebooks/05_random_forest_naive_bayes.ipynb` - Random Forest and Naive Bayes comparison on the same split.
- `notebooks/06_xgboost_comparison.ipynb` - XGBoost training and validation comparison.
- `notebooks/07_knn_baseline.ipynb` - KNN feasibility baseline using stratified training and validation samples.
- `models/logistic_regression_baseline.joblib` - small baseline checkpoint with preprocessing, model and configuration.
- `models/weighted_logistic_regression.joblib` and `models/decision_tree_baseline.joblib` - checkpoints from notebook 04.
- `models/gaussian_naive_bayes.joblib` and `models/random_forest_baseline.joblib` - checkpoints from notebook 05.
- `models/xgboost_baseline.joblib` - XGBoost pipeline checkpoint; `models/xgboost_baseline.ubj` - native booster only, requiring the pipeline preprocessing.
- `notebooks/08_artificial_neural_network.ipynb` - full-training-partition PyTorch ANN.
- `notebooks/09_final_model_comparison.ipynb` - seven-model validation comparison and exploratory test evaluation.
- `notebooks/10_robustness_ablation.ipynb` - feature ablations and separate chronological stress test.
- `models/ann_baseline.pt`, `models/ann_preprocessor.joblib` and `models/ann_baseline.json` - ANN weights, preprocessing and metadata.
- `models/knn_baseline.joblib` - sampled-training KNN checkpoint; it contains transformed rows from the synthetic training sample.
- `models/robustness/` - native XGBoost robustness boosters and their preprocessing pipelines.
- `demo/` - local interactive prediction demo using the selected XGBoost refit.
- `src/` - reusable project code.
- `results/figures/` and `results/metrics/` - generated results.
- `reports/` - report materials.

See [data/README.md](data/README.md) for dataset download and placement. Never load a joblib checkpoint from an untrusted source; loading it can execute code.

## Environment and running the baseline

The current working environment is Windows 64-bit, Python 3.15.2, and the pinned packages in `requirements.txt`. From an existing matching environment, install with `python -m pip install -r requirements.txt`. To create a new environment on this computer, first confirm the Python 3.15.2 executable location, then run in PowerShell from the repository root:

```powershell
& "$env:LOCALAPPDATA\Python\pythoncore-3.15-64\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On another computer, use that computer's Python 3.15.2 executable instead. In VS Code, open a notebook, select the matching `.venv` kernel and click **Run All**. If `.venv` already exists, use it rather than recreating it; the commands above create an environment only when needed.

Running `03_logistic_regression_baseline.ipynb` reads the original CSV, verifies its SHA-256, trains the model, displays validation metrics and charts, and writes or replaces the baseline checkpoint. It does not evaluate the model on the reserved test partition.

Running `04_model_comparison.ipynb` retrains the unweighted and class-weighted logistic models and a decision tree using the same split, compares validation results and writes the two additional checkpoints. This notebook does not score the test partition.

Running `05_random_forest_naive_bayes.ipynb` verifies and loads the earlier trusted logistic and decision-tree checkpoints, trains Gaussian Naive Bayes and a resource-limited Random Forest, reports validation results, and saves two more checkpoints. The forest uses 20 trees and a 10% bootstrap sample per tree; this notebook does not score the test partition.

Running `06_xgboost_comparison.ipynb` trains CPU XGBoost, compares validation results with the stored tree and forest baselines, and saves and verifies the XGBoost checkpoint and native booster. It does not score the test partition.

Running `07_knn_baseline.ipynb` trains a resource-limited KNN model on a stratified 50,000-row training sample, evaluates it on a stratified 100,000-row validation sample, selects a threshold by validation F1, and saves the checkpoint. These sampled validation results are not directly comparable to full-validation results; this notebook does not score the test partition.

Earlier model notebooks can export validation metrics and figures. Notebook 09 saves the seven-model validation comparison and the selected model’s reserved-test metrics; notebook 10 saves the robustness tables and figure.

After the earlier baselines, run notebooks 07 and 08, then notebook 10, then notebook 09. Notebook 10 trains the documented full-feature XGBoost refit used in notebook 09, as well as ablations and a chronological check. Notebook 09 scores KNN on the full validation partition despite its sampled training set, selects the model by validation average precision, and reports the selected model on the random test partition. The test data was previously inspected, and the two protocols overlap; these are exploratory evaluations, not independent external tests.

**XGBoost checkpoint note:** Notebook 09 uses the full-feature refit from notebook 10 and its matching preprocessor. A previously supplied native booster achieved validation AP 0.8482, inconsistent with notebook 06’s cached AP 0.7823; its provenance is uncertain. The previous test result is preserved in `results/metrics/09_previous_native_exploration.json`. The team checkpoint remains available for historical reference. `scripts/rebuild_xgboost_pipeline.py` can package the documented refit as a local joblib pipeline. Load joblib files only from trusted sources.

For exact commands, checkpoints, split details, limitations and commit-history instructions, see [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Reproducibility status and limitations

The notebooks record package versions, the input fingerprint, feature choices, checkpoints and the seed and procedure for a stratified 70/15/15 split. They fit preprocessing on training rows and select thresholds using validation data. Results may vary across platforms and library versions. A fresh environment on this machine passed dependency and checkpoint smoke checks; full retraining on an independent machine remains pending. See REPRODUCIBILITY.md for the exact scope.

The preceding exploratory notebook examined aggregate properties of the complete dataset, so the reserved test partition has been included in that aggregate exploration and it was scored more than once while investigating checkpoint provenance. The transaction-level random split is not a chronological or account-disjoint evaluation. PaySim is synthetic and these results do not establish real-world performance.
