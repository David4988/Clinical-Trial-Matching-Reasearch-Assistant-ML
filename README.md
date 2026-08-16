# Clinical-Trial ML Experiments

A **temporary, standalone machine-learning experimentation workspace** for a
hackathon clinical-trial patient-monitoring project.

> **This repository is an experimentation/training workspace. It is independent
> from the main clinical-trial application.** It has no runtime dependency on that
> app and shares no code with it.

---

## 1. What this repository IS

A place to go from a raw clinical time-series dataset to a trained
deterioration-prediction baseline model:

```
dataset ingestion → inspection → preprocessing → feature engineering →
classical ML experiments → evaluation → explainability → model artifact
```

The resulting model artifact (under `models/`) can later be **hand-integrated** by
another developer into the main application.

## 2. What this repository is NOT

It does **not** contain, and will not grow, any of:
frontend, FastAPI/REST API, database, authentication, the production
`RiskProvider`, a clinical protocol engine, patient notifications, an
LLM/RAG decision-maker, dosing logic, deployment/Kubernetes, or distributed
training. It never fabricates data columns or labels, and it makes no clinical
validity claims the data cannot support.

## 3. Project objective

> Given a patient's recent longitudinal clinical observations, estimate the
> probability that the patient will deteriorate within a future prediction horizon.

The exact target and horizon are **not finalized**. You inspect the dataset first,
then set the target in `configs/baseline.yaml`. The primary dataset is the
**PhysioNet 2019 Sepsis Challenge**.

## 4. Repository structure

```
├── README.md                    ← you are here
├── docs/EXPERIMENT_COOKBOOK.md  ← step-by-step experiments (start here after setup)
├── requirements.txt
├── train.py / evaluate.py / predict.py
├── configs/baseline.yaml        ← all tunable settings
├── scripts/                     ← download_data, make_synthetic_sample, inspect_dataset, prepare_data
├── src/                         ← reusable pipeline code (data, preprocessing, features, models, evaluation, explainability, utils)
├── notebooks/                   ← EDA / visualization only
├── data/{raw,processed,samples} ← raw & processed are git-ignored; samples holds the tiny synthetic set
├── experiments/                 ← copy configs here for your experiments
├── models/  reports/  logs/     ← artifacts, metrics, per-run logs (git-ignored)
└── tests/
```

### ⚠️ Safe experimentation area vs. core pipeline

If you are new here, **change these first** (the "safe area"):

| Safe to edit          | Use it for                                                    |
| --------------------- | ------------------------------------------------------------- |
| `notebooks/`          | EDA, plots, trying feature ideas                              |
| `configs/`            | which models run, feature ops, rolling windows, thresholds    |
| `experiments/`        | copies of configs for specific experiments                    |

**Generally do NOT modify** the core pipeline during normal experimentation:

| Core pipeline (leave alone unless needed)                        |
| --------------------------------------------------------------- |
| `src/`, `scripts/`, `train.py`, `evaluate.py`, `predict.py`      |

Only change core pipeline code when an experiment reveals a genuinely missing
capability or a bug. Most experiments are just config edits.

## 5. Environment setup

Requires **Python 3.11** (recommended — every dependency, including SHAP,
installs from prebuilt wheels with no compiler).

```bash
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**macOS only:** XGBoost needs the OpenMP runtime. If `import xgboost` fails with a
`libomp.dylib` error, run:

```bash
brew install libomp
```

> Note on Python 3.14: SHAP has no prebuilt wheel for 3.14 yet, so use 3.11 (or
> 3.12/3.13). The code still runs on 3.14 — SHAP just degrades to native feature
> importances (see §12).

## 6. Dataset setup

The PhysioNet 2019 data is public (no credentials). Download a laptop-friendly
subset, or the full set:

```bash
python scripts/download_data.py --set A --limit 2000   # subset (recommended to start)
python scripts/download_data.py --set A                # full training set A
python scripts/download_data.py --set B                # training set B
```

Files land in `data/raw/training_setA/pNNNNNN.psv`. For **bulk** downloads,
`wget -r` is faster than this script (it prints the exact command if a download
fails).

**No data yet? No problem.** A tiny synthetic sample lets you run everything
immediately:

```bash
python scripts/make_synthetic_sample.py    # writes data/samples/synthetic_setA/
```

> The synthetic sample is **fake, non-clinical** data used only to smoke-test the
> pipeline. Never draw conclusions from it.

## 7. Dataset inspection

Always inspect before training:

```bash
python scripts/inspect_dataset.py --data data/samples/synthetic_setA
# or
python scripts/inspect_dataset.py --data data/raw/training_setA
```

Writes `reports/dataset_audit_<timestamp>.json` and `.md` with: patient/row
counts, columns, dtypes, missingness, sampling interval, available
vitals/labs/demographics, label balance, per-patient counts, data-quality flags,
**where the data differs from the app's conceptual schema**, and feasible-horizon
notes.

## 8. Quick mode

For fast iteration / weaker machines (subsamples patients, smaller models):

```bash
python train.py --mode quick
```

## 9. Full mode

For stronger machines (all patients, larger models). Point it at real data:

```bash
python train.py --mode full --data data/raw/training_setA
```

## 10. How to run training

```bash
python train.py --mode quick                      # synthetic sample (default)
python train.py --mode quick --data data/raw/training_setA
python train.py --mode quick --models logistic_regression,xgboost
```

Each run: builds a leak-free design matrix (patient-level split), trains every
model in `model.candidates`, evaluates on the held-out patients, logs a per-run
folder, writes a comparison report, and saves the best model.

## 11. How to evaluate

```bash
python evaluate.py                     # latest best model on the cached test set
python evaluate.py --model deterioration_xgboost
```

Prints headline metrics, a **threshold sweep**, and calibration bins; writes
`reports/evaluation_<timestamp>.json`.

## 12. How to run inference

```bash
python predict.py --demo                       # one row from the cached test set
python predict.py --input my_features.json     # a JSON object of {feature: value}
```

Returns structured JSON:

```json
{
  "prediction": {"deterioration_probability": 0.76, "prediction_horizon_hours": null},
  "contributors": [{"feature": "O2Sat_min_1h", "impact": 0.11}],
  "explanation_method": "shap_local",
  "model": {"name": "deterioration-random_forest", "version": "baseline-v1"}
}
```

`contributors` come from SHAP for tree models (when available), otherwise from the
model's native importances. This is **not** the app's `RiskProvider` — it is only
the experiment repo's local inference.

## 13. Where models / reports / logs are stored

| Location                              | Contents                                             |
| ------------------------------------- | ---------------------------------------------------- |
| `models/deterioration_<model>/`       | `model.joblib`, `feature_columns.json`, `metadata.json`, `metrics.json` |
| `reports/`                            | dataset audits, model comparisons, evaluations (JSON + MD) |
| `logs/<run_id>/`                      | `config.yaml`, `metrics.json`, `feature_importance.json`, `run.log` |
| `data/processed/dataset.joblib`       | cached train/test design matrices (reused by evaluate/predict) |

`data/raw/`, `data/processed/`, `models/*`, `logs/` and generated reports are
git-ignored — never commit large data or model artifacts.

## 14. How to add a new experiment

1. Copy the config: `cp configs/baseline.yaml experiments/exp_myidea.yaml`
2. Edit the copy (features, models, windows, threshold…).
3. Run it: `python train.py --mode quick --config experiments/exp_myidea.yaml`
4. Compare `reports/model_comparison_*.json` and the per-run `logs/`.

See **`docs/EXPERIMENT_COOKBOOK.md`** for ready-made experiments.

## 15. What metrics matter

**Do not optimise for accuracy** — deterioration is rare, so a model that always
predicts "fine" looks accurate but is useless. Watch:

- **Recall / sensitivity** and **false-negative rate** — a missed deterioration is
  the costliest error.
- **AUPRC** — the honest headline metric under class imbalance (model selection
  default).
- **AUROC, precision, F1, specificity**, confusion matrix, calibration.
- **Early-warning timing** — how far ahead a true event is flagged matters as much
  as whether it is flagged. Use the threshold sweep in `evaluate.py` to choose an
  operating point deliberately.

## 16. Current limitations

- **PhysioNet 2019 ≠ the app's schema.** It has no `dose`, `drug_id`, `trial_id`,
  wall-clock `timestamp`, `symptoms`, or `adverse_events`. `ICULOS` is a relative
  hour index, not a real timestamp. These gaps are reported by the audit and must
  not be fabricated.
- **Labs are extremely sparse** (>90% missing for many); only vitals are used for
  features by default.
- **Tiny data → poor models.** On a 40-patient subset the models may predict
  all-negative (recall 0) — that is expected, not a bug. Use a few thousand
  patients (or the full set) for meaningful results.
- **Baselines only.** Logistic Regression, Random Forest, XGBoost — CPU-friendly,
  no deep learning, no hyperparameter search beyond mode presets.
- **Target not finalized.** `target.prediction_horizon_hours` /
  `input_window_hours` are `null` until you decide them after inspection.

---

### Full smoke test (verifies the repo end to end, ~30–60s)

```bash
python scripts/make_synthetic_sample.py
python scripts/inspect_dataset.py --data data/samples/synthetic_setA
python train.py --mode quick
python evaluate.py
python predict.py --demo
pytest -q
```
