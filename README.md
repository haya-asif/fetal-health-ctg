# Fetal Health Classification from Cardiotocography

An end-to-end clinical-ML pipeline that classifies fetal state
(**Normal / Suspect / Pathologic**) from 21 features extracted from
cardiotocogram (CTG) traces — fetal heart-rate and uterine-contraction signals
used in labour monitoring. Evaluated the way a fetal-monitoring aid should be:
on whether it catches **Pathologic** cases, whether its probabilities are
trustworthy, whether it is stable across monitoring conditions, which signals
drive a Pathologic call, and where the alert threshold belongs.

## Why this framing

In intrapartum monitoring the catastrophic error is a **missed Pathologic
trace**. So the safety-critical metric is **Pathologic recall**, the probability
of a Pathologic state is calibrated and thresholded explicitly, and the model is
checked for stability and interpretability — because a monitor a clinician can't
interrogate won't be trusted.

## Data

[UCI Cardiotocography](https://archive.ics.uci.edu/dataset/193/cardiotocography)
— 2,126 CTG traces, 21 features, 3-class target **NSP** (Normal 1,655 / Suspect
295 / Pathologic 176; Pathologic is only **8%**).
Features include baseline FHR (`LB`), accelerations (`AC`), decelerations
(`DL/DS/DP`), and short/long-term variability measures (`ASTV/MSTV/ALTV/MLTV`).

## Approach

| Pillar | What it does |
|---|---|
| **Models** | Logistic regression (interpretable baseline) and `HistGradientBoostingClassifier`, both `class_weight="balanced"` for the 8% Pathologic minority. |
| **Cross-validation** | Stratified 5-fold; macro-F1, balanced accuracy, and per-class recall, with **Pathologic recall** as the safety-critical number. |
| **Calibration** | Reliability curve + Brier score for `P(Pathologic)`, before and after **isotonic** recalibration. |
| **Robustness** | CTG has no demographics, so instead of a demographic fairness audit: Pathologic recall across **uterine-contraction-activity** tertiles — does detection hold whether or not the mother is contracting? |
| **Explainability** | Permutation importance + odds ratios (per +1 SD) — which CTG signals drive a Pathologic call. |
| **Decision threshold** | Recall/precision vs alert threshold, plus an expected-cost curve (a missed Pathologic case costed at 8× a false alarm). |

Reproducible: fixed seed, pinned requirements, one script, figures regenerated on run.

## Results (5-fold CV)

| Metric | Value |
|---|---|
| Best model | Gradient Boosting |
| Macro-F1 | 0.921 (vs 0.776 logistic) |
| **Pathologic recall** | **0.915** (10 of 176 missed) |
| Pathologic Brier (uncalibrated → isotonic) | 0.011 → 0.009 |
| Top drivers of Pathologic | **abnormal short-term variability (ASTV)**, long-term variability (ALTV), accelerations (AC), decelerations (DP) |
| Pathologic recall across uterine-activity bands | 0.853 – 0.941 (stable) |
| Threshold for 95% Pathologic recall | P ≥ 0.28 (precision 0.90) |

**Three findings worth stating plainly:**

1. **The model keys on the right signals.** Abnormal short-term variability
   (ASTV) is by far the strongest predictor, followed by long-term variability
   and decelerations — exactly the features obstetricians read a CTG for. The
   model isn't exploiting an artifact; it's learning fetal-distress physiology.
2. **Already well-calibrated.** Unlike the imbalanced diabetes model, the boosted
   CTG probabilities are near-perfectly calibrated out of the box (Brier 0.011),
   so isotonic recalibration barely changes them. Calibration is a *check you
   run*, not a transform you always need — and here the check passes.
3. **A genuinely usable operating point.** Because Pathologic traces are fairly
   separable, the model can catch **95% of Pathologic cases at 90% precision**
   (threshold 0.28) — high sensitivity without drowning clinicians in false
   alarms, the rare case where the safety/precision trade-off is gentle.

| | |
|---|---|
| ![confusion matrix](outputs/confusion_matrix.png) | ![calibration](outputs/calibration.png) |
| ![feature importance](outputs/feature_importance.png) | ![threshold analysis](outputs/threshold_analysis.png) |

## Run

```bash
pip install -r requirements.txt
python fetal_health.py           # first run auto-downloads the dataset from UCI
```

## Limitations & next steps

Features are pre-extracted from CTG traces (not raw signal), the dataset is
single-source, and labels come from expert consensus rather than neonatal
outcomes. **Not validated for clinical use.** Natural extensions: validation
against actual delivery outcomes, per-class calibration, and a sequence model on
the raw FHR trace rather than summary features.
