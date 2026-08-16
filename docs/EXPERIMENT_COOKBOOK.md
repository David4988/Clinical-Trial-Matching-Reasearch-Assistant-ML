# Experiment Cookbook

A hands-on list of experiments you can run **without understanding the whole
codebase**. Each one is mostly a config edit plus one command.

## Before you start (once)

```bash
source .venv/bin/activate
python scripts/make_synthetic_sample.py                       # or download real data
python scripts/inspect_dataset.py --data data/samples/synthetic_setA
```

Then for real experiments, download a decent chunk of real data:

```bash
python scripts/download_data.py --set A --limit 2000
```

> Tip: use `--data data/raw/training_setA` in the commands below to run on real
> data instead of the synthetic sample. Small subsets (≤ a few hundred patients)
> will give poor metrics — that is expected.

**How the config works:** `configs/baseline.yaml` controls everything. To keep
experiments tidy, copy it into `experiments/` and pass `--config` to point at your
copy. You do **not** edit anything in `src/`.

**Where results go:**
- `reports/model_comparison_<timestamp>.json` — the comparison table
- `logs/<run_id>/` — per-model config, metrics, feature importances
- `models/deterioration_<best>/` — the saved best model

Record results in the table at the bottom of this file.

---

## Experiment 1 — Baseline features + Logistic Regression

**Goal:** establish a simple, fast, linear baseline.

**What to change:** copy the config and keep only logistic regression.
```bash
cp configs/baseline.yaml experiments/exp1_logreg.yaml
# in exp1_logreg.yaml set:  model.candidates: [logistic_regression]
```

**Command:**
```bash
python train.py --mode quick --config experiments/exp1_logreg.yaml
```

**Metrics to inspect:** `auprc`, `recall`, `false_negative_rate` in the printed
table and in `reports/model_comparison_*.json`.

**Result to record:** AUPRC and recall for logistic regression. This is your
floor — later models should beat it.

---

## Experiment 2 — Baseline features + Random Forest

**Goal:** see whether a non-linear tree ensemble improves over the linear baseline.

**What to change:**
```bash
cp configs/baseline.yaml experiments/exp2_rf.yaml
# set:  model.candidates: [random_forest]
```

**Command:**
```bash
python train.py --mode quick --config experiments/exp2_rf.yaml
```

**Metrics to inspect:** `auprc` and `recall` vs. Experiment 1. Also open the run's
`logs/<run_id>/feature_importance.json` to see which features the forest relied on.

**Result to record:** RF AUPRC/recall and the top 5 features.

---

## Experiment 3 — Baseline features + XGBoost

**Goal:** try gradient boosting, usually the strongest classical baseline.

**What to change:**
```bash
cp configs/baseline.yaml experiments/exp3_xgb.yaml
# set:  model.candidates: [xgboost]
```

**Command:**
```bash
python train.py --mode quick --config experiments/exp3_xgb.yaml
```

**Metrics to inspect:** `auprc`, `recall`, and calibration via
`python evaluate.py` (threshold sweep). `scale_pos_weight` is set automatically
from the class balance.

**Result to record:** XGBoost AUPRC/recall; note the best threshold from the sweep.

> Shortcut: run all three at once with the default config
> (`model.candidates: [logistic_regression, random_forest, xgboost]`):
> ```bash
> python train.py --mode quick
> ```

---

## Experiment 4 — Add temporal trend / rolling features

**Goal:** test whether trend features (slopes, deltas, longer rolling windows)
help the models detect deterioration earlier.

**What to change:** in a config copy, expand the feature operations and windows:
```yaml
features:
  base_columns: [HR, O2Sat, Temp, SBP, MAP, DBP, Resp]
  operations: [current, mean, std, min, max, delta, slope, missing_indicator]
  rolling_windows_hours: [1, 3, 6, 12]     # added 12h
```
Compare against a "current value only" variant:
```yaml
  operations: [current, missing_indicator]
  rolling_windows_hours: [1]
```

**Command (run both, compare):**
```bash
python train.py --mode quick --config experiments/exp4_trends.yaml
python train.py --mode quick --config experiments/exp4_current_only.yaml
```

**Metrics to inspect:** does AUPRC/recall improve when trend features are added?
Check `feature_importance.json` — are `*_slope_*` / `*_delta_*` features ranked
highly?

**Result to record:** AUPRC/recall with vs. without trend features, and whether
trend features appear in the top importances.

---

## Experiment 5 — Compare input windows (1h / 3h / 6h)

**Goal:** find how much look-back history helps.

**What to change:** create three config copies differing only in the rolling
window(s), and document your intended look-back in `target.input_window_hours`:
```yaml
# exp5_1h.yaml
features: { rolling_windows_hours: [1] }
target:   { input_window_hours: 1 }
# exp5_3h.yaml -> rolling_windows_hours: [1, 3], input_window_hours: 3
# exp5_6h.yaml -> rolling_windows_hours: [1, 3, 6], input_window_hours: 6
```

**Command:**
```bash
python train.py --mode quick --config experiments/exp5_1h.yaml
python train.py --mode quick --config experiments/exp5_3h.yaml
python train.py --mode quick --config experiments/exp5_6h.yaml
```

**Metrics to inspect:** AUPRC/recall as the window grows. More history usually
helps up to a point, then plateaus or adds noise.

**Result to record:** the window that gives the best AUPRC without hurting recall.

---

## Results log

| Exp | Model / change            | Data (subset)     | AUPRC | Recall | FNR | Notes |
| --- | ------------------------- | ----------------- | ----- | ------ | --- | ----- |
| 1   | Logistic Regression       |                   |       |        |     |       |
| 2   | Random Forest             |                   |       |        |     |       |
| 3   | XGBoost                   |                   |       |        |     |       |
| 4   | + trend features          |                   |       |        |     |       |
| 5   | input window = ?          |                   |       |        |     |       |

> Reminder: prefer **AUPRC** and **recall** over accuracy. A missed deterioration
> (false negative) is the costliest error.
