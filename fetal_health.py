"""
Fetal Health Classification from Cardiotocography: modeling, calibration,
robustness, explainability, and clinical decision-threshold analysis.

Predicts fetal state (Normal / Suspect / Pathologic) from 21 features extracted
from cardiotocogram (CTG) traces - fetal heart rate and uterine contraction
signals. Judged on what matters in fetal monitoring: catching Pathologic cases
(recall), trustworthy probabilities (calibration), stable performance across
heart-rate regimes (robustness), which signals drive a Pathologic call
(explainability), and where the alert threshold should sit.

Usage:
    python fetal_health.py [path_to_csv]       # default auto-downloads from UCI

Dataset: UCI Cardiotocography (id=193)
    https://archive.ics.uci.edu/dataset/193/cardiotocography
    2,126 traces, 21 features, target NSP (1=Normal, 2=Suspect, 3=Pathologic).
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (confusion_matrix, balanced_accuracy_score, f1_score,
                             recall_score, precision_recall_curve, brier_score_loss)

RANDOM_STATE = 42
OUT = "outputs"
DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "cardiotocography.csv"
LABELS = ["Normal", "Suspect", "Pathologic"]      # NSP 1/2/3 -> 0/1/2
PATH = 2                                            # the safety-critical class
COST_FN_OVER_FP = 8.0                               # a missed Pathologic case is very costly
FEATURES = ["LB", "AC", "FM", "UC", "DL", "DS", "DP", "ASTV", "MSTV", "ALTV",
            "MLTV", "Width", "Min", "Max", "Nmax", "Nzeros", "Mode", "Mean",
            "Median", "Variance", "Tendency"]
os.makedirs(OUT, exist_ok=True)


def load_data(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    print(f"{path} not found - downloading UCI Cardiotocography (id=193)...")
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=193)
    out = pd.concat([ds.data.features.copy(), ds.data.targets.copy()], axis=1)
    out.to_csv(path, index=False)
    return out


df = load_data(DATA_PATH)
missing = set(FEATURES + ["NSP"]) - set(df.columns)
if missing:
    raise SystemExit(f"CSV missing columns: {missing}\nFound: {list(df.columns)}")

df = df.dropna(subset=FEATURES + ["NSP"])
print(f"Loaded {len(df)} CTG traces | exact-duplicate rows: {int(df.duplicated(subset=FEATURES).sum())}")

X = df[FEATURES].values
y = (df["NSP"].astype(int) - 1).values             # 1/2/3 -> 0/1/2
y_path = (y == PATH).astype(int)
print("Class balance:", {LABELS[k]: int((y == k).sum()) for k in range(3)})

# --------------------------------------------------------------------- EDA
counts = [int((y == k).sum()) for k in range(3)]
plt.figure(figsize=(5, 3.2))
plt.bar(LABELS, counts, color=["#4C9F70", "#E0A458", "#C1462F"])
plt.title("Fetal-state distribution"); plt.ylabel("traces"); plt.tight_layout()
plt.savefig(f"{OUT}/class_distribution.png", dpi=130); plt.close()

# --------------------------------------------------------------------- models + CV
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced",
                           random_state=RANDOM_STATE)),
    "Gradient Boosting": HistGradientBoostingClassifier(
        class_weight="balanced", random_state=RANDOM_STATE),
}

print("\n=== 5-fold stratified cross-validation ===")
oof, best_name, best_score = {}, None, -1.0
for name, model in models.items():
    pred = cross_val_predict(model, X, y, cv=skf)
    oof[name] = pred
    macro_f1 = f1_score(y, pred, average="macro")
    rec = recall_score(y, pred, average=None)
    print(f"\n{name}\n  macro-F1={macro_f1:.3f}  balanced-acc={balanced_accuracy_score(y, pred):.3f}")
    print(f"  recall  Normal={rec[0]:.3f}  Suspect={rec[1]:.3f}  Pathologic={rec[2]:.3f}"
          f"   <- Pathologic recall is the safety-critical number")
    if macro_f1 > best_score:
        best_name, best_score = name, macro_f1
best_model = models[best_name]
pred_best = oof[best_name]
print(f"\nBest by macro-F1: {best_name}")

cm = confusion_matrix(y, pred_best)
plt.figure(figsize=(4.4, 3.8))
plt.imshow(cm, cmap="Blues")
plt.xticks(range(3), LABELS, rotation=20); plt.yticks(range(3), LABELS)
plt.xlabel("predicted"); plt.ylabel("actual"); plt.title(f"Confusion matrix - {best_name}")
for i in range(3):
    for j in range(3):
        plt.text(j, i, cm[i, j], ha="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout(); plt.savefig(f"{OUT}/confusion_matrix.png", dpi=130); plt.close()

# --------------------------------------------------------------------- calibration
print("\n=== Calibration of P(Pathologic) ===")
proba_uncal = cross_val_predict(best_model, X, y, cv=skf, method="predict_proba")[:, PATH]
calibrated = CalibratedClassifierCV(best_model, method="isotonic", cv=skf)
proba_cal = cross_val_predict(calibrated, X, y, cv=skf, method="predict_proba")[:, PATH]
brier_uncal = brier_score_loss(y_path, proba_uncal)
brier_cal = brier_score_loss(y_path, proba_cal)
print(f"  Brier (Pathologic)  uncalibrated={brier_uncal:.3f}  ->  isotonic={brier_cal:.3f}  (lower better)")

fx_u, fy_u = calibration_curve(y_path, proba_uncal, n_bins=10, strategy="quantile")
fx_c, fy_c = calibration_curve(y_path, proba_cal, n_bins=10, strategy="quantile")
plt.figure(figsize=(4.6, 4.2))
plt.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
plt.plot(fy_u, fx_u, "o-", color="#C1462F", label=f"uncalibrated (Brier {brier_uncal:.3f})")
plt.plot(fy_c, fx_c, "s-", color="#2F6FC1", label=f"isotonic (Brier {brier_cal:.3f})")
plt.xlabel("predicted P(Pathologic)"); plt.ylabel("observed frequency")
plt.title("Reliability curve"); plt.legend(fontsize=8); plt.tight_layout()
plt.savefig(f"{OUT}/calibration.png", dpi=130); plt.close()

# --------------------------------------------------------------------- robustness audit
# CTG has no patient demographics, so this is a robustness check (not a demographic
# fairness audit): does Pathologic detection hold regardless of uterine-contraction
# activity? Equal-frequency tertiles (via rank) so no band is empty.
print("\n=== Robustness audit: Pathologic recall by uterine-activity band ===")
band_labels = ["low UC", "med UC", "high UC"]
bands = pd.qcut(pd.Series(df["UC"].values).rank(method="first"), 3, labels=band_labels)
rows = []
for b in band_labels:
    m = np.asarray(bands == b)
    n, n_path = int(m.sum()), int(y_path[m].sum())
    rec = recall_score(y_path[m], (pred_best[m] == PATH).astype(int),
                       zero_division=0) if n_path else float("nan")
    rows.append((b, n, n_path, rec))
    print(f"  {b:>8}: n={n:<5} Pathologic={n_path:<4} recall={rec:.3f}")
sub = pd.DataFrame(rows, columns=["band", "n", "n_path", "recall"])
plt.figure(figsize=(5.2, 3.4))
plt.bar(sub["band"], sub["recall"], color="#2F6FC1")
plt.ylim(0, 1); plt.ylabel("Pathologic recall"); plt.xlabel("uterine-contraction activity")
plt.title("Pathologic recall by uterine-activity band"); plt.tight_layout()
plt.savefig(f"{OUT}/subgroup_recall.png", dpi=130); plt.close()

# --------------------------------------------------------------------- explainability
print("\n=== Feature importance ===")
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y,
                                       random_state=RANDOM_STATE)
imp_model = HistGradientBoostingClassifier(class_weight="balanced",
                                           random_state=RANDOM_STATE).fit(Xtr, ytr)
perm = permutation_importance(imp_model, Xte, yte, scoring="f1_macro",
                              n_repeats=30, random_state=RANDOM_STATE)
order = np.argsort(perm.importances_mean)
print("  top permutation importance (drop in macro-F1 when shuffled):")
for i in order[::-1][:8]:
    print(f"    {FEATURES[i]:>10}: {perm.importances_mean[i]:.3f}")

lr_or = make_pipeline(StandardScaler(),
                      LogisticRegression(max_iter=2000, class_weight="balanced",
                                         random_state=RANDOM_STATE)).fit(X, y_path)
odds = np.exp(lr_or.named_steps["logisticregression"].coef_[0])
or_order = np.argsort(odds)
print("  strongest odds ratios for Pathologic (per +1 SD):")
for i in or_order[::-1][:8]:
    print(f"    {FEATURES[i]:>10}: {odds[i]:.2f}x")

topk = order[::-1][:10][::-1]
oro = or_order[::-1][:10][::-1]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
ax[0].barh([FEATURES[i] for i in topk], perm.importances_mean[topk], color="#2F6FC1")
ax[0].set_title("Permutation importance (top 10)"); ax[0].set_xlabel("drop in macro-F1")
colors = ["#C1462F" if odds[i] >= 1 else "#4C9F70" for i in oro]
ax[1].barh([FEATURES[i] for i in oro], odds[oro], color=colors)
ax[1].axvline(1.0, color="k", lw=1, ls="--")
ax[1].set_title("Odds ratio for Pathologic (per +1 SD, top 10)"); ax[1].set_xlabel("odds multiplier")
plt.tight_layout(); plt.savefig(f"{OUT}/feature_importance.png", dpi=130); plt.close()

# --------------------------------------------------------------------- threshold analysis
print("\n=== Decision-threshold analysis (Pathologic alert) ===")
prec, rec, thr = precision_recall_curve(y_path, proba_cal)
prec, rec = prec[:-1], rec[:-1]
TARGET_RECALL = 0.95
ok = rec >= TARGET_RECALL
if ok.any():
    j = np.where(ok)[0][-1]
    t_star, r_star, p_star = thr[j], rec[j], prec[j]
    print(f"  to catch >= {TARGET_RECALL:.0%} of Pathologic cases: threshold={t_star:.2f}"
          f"  -> recall={r_star:.2f}, precision={p_star:.2f}")

grid = np.linspace(0.01, 0.99, 99)
fn = np.array([int(((proba_cal < t) & (y_path == 1)).sum()) for t in grid])
fp = np.array([int(((proba_cal >= t) & (y_path == 0)).sum()) for t in grid])
cost = COST_FN_OVER_FP * fn + fp
t_cost = grid[int(np.argmin(cost))]
print(f"  cost-minimising threshold (FN={COST_FN_OVER_FP:.0f}x FP): {t_cost:.2f}")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
ax[0].plot(thr, rec, label="recall (sensitivity)", color="#2F6FC1")
ax[0].plot(thr, prec, label="precision (PPV)", color="#C1462F")
ax[0].axhline(TARGET_RECALL, color="gray", ls=":", lw=1)
if ok.any():
    ax[0].axvline(t_star, color="k", ls="--", lw=1, label=f"op. point {t_star:.2f}")
ax[0].set_xlabel("alert threshold on P(Pathologic)"); ax[0].set_ylabel("score")
ax[0].set_title("Recall / precision vs threshold"); ax[0].legend(fontsize=8)
ax[1].plot(grid, cost / cost.min(), color="#6A4C93")
ax[1].axvline(t_cost, color="k", ls="--", lw=1, label=f"min cost {t_cost:.2f}")
ax[1].set_xlabel("alert threshold on P(Pathologic)"); ax[1].set_ylabel("relative expected cost")
ax[1].set_title(f"Expected cost (missed = {COST_FN_OVER_FP:.0f}x false alarm)"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/threshold_analysis.png", dpi=130); plt.close()

# --------------------------------------------------------------------- summary
print("\n=== SUMMARY (for the README) ===")
print(f"Best model: {best_name} | macro-F1 {best_score:.3f}")
print(f"Pathologic recall (CV): {recall_score(y, pred_best, average=None)[PATH]:.3f}")
print(f"Calibration (Pathologic Brier): {brier_uncal:.3f} -> {brier_cal:.3f} after isotonic")
print(f"Pathologic recall range across uterine-activity bands: "
      f"{np.nanmin(sub['recall']):.3f}-{np.nanmax(sub['recall']):.3f}")
print(f"Top driver of Pathologic: {FEATURES[order[-1]]} (perm importance {perm.importances_mean[order[-1]]:.3f})")
if ok.any():
    print(f"Operating point for {TARGET_RECALL:.0%} recall: threshold {t_star:.2f}, precision {p_star:.2f}")
print("Figures saved to ./outputs/")
