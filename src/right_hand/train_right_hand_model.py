# src/right_hand/train_right_hand_model.py

from pathlib import Path
import textwrap

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    StratifiedKFold,
    train_test_split,
    cross_validate,
    RandomizedSearchCV,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)
from joblib import dump

from src.config import ROOT

# ---------------- Paths and features ----------------

DATA = ROOT / "data" / "hand_right_samples.csv"
OUT_MODEL = ROOT / "outputs" / "hand_right_model.pkl"
OUT_REPORT = ROOT / "outputs" / "hand_right_model_report.txt"
OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)

FEATS = [
    "wrist_ext",
    "ulnar_dev",
    "finger_spread",
    "speed",
    "ext_mean_1s",
    "speed_mean_1s",
    "rest_ratio",
]


def main():
    lines = []
    def log(msg: str = ""):
        print(msg)
        lines.append(msg)

    log(f"[INFO] Loading data from: {DATA}")

    if not DATA.exists():
        log("[ERROR] Right hand dataset not found. Please collect data first.")
        return

    df = pd.read_csv(DATA)

    # Keep only valid labels: 1 = OK, 2 = RISCO
    df = df[df["label"].isin([1, 2])].copy()
    df = df.dropna(subset=FEATS + ["label"])

    if df.empty:
        log("[ERROR] Dataset has no valid rows after filtering.")
        return

    # Ensure numeric features
    for c in FEATS:
        df[c] = df[c].astype(float)

    # y: 1 = risco, 0 = ok
    y = (df["label"].values == 2).astype(int)
    X = df[FEATS].values

    log(f"[INFO] Number of samples: {len(df)}")
    log("[INFO] Class distribution (0=OK, 1=RISCO):")
    log(str(pd.Series(y).value_counts()))

    # ---------------- Base model (pipeline) ----------------
    base_clf = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(
                n_estimators=300,
                max_depth=10,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )),
        ]
    )

    # ---------------- Hyperparameter search ----------------
    log("\n[INFO] Randomized hyperparameter search (5-fold, scoring=f1)...")

    param_distributions = {
        "rf__n_estimators": [200, 300, 400, 500],
        "rf__max_depth": [8, 10, 12, 14, None],
        "rf__min_samples_leaf": [2, 3, 4, 5],
        "rf__max_features": ["sqrt", "log2", 0.5, 0.8],
    }

    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        estimator=base_clf,
        param_distributions=param_distributions,
        n_iter=20,
        scoring="f1",
        cv=inner_cv,
        n_jobs=-1,
        verbose=2,
        random_state=42,
    )

    search.fit(X, y)

    log("\n[INFO] Best hyperparameters found:")
    log(str(search.best_params_))
    log(f"[INFO] Best CV f1 score: {search.best_score_:.3f}")

    best_clf = search.best_estimator_

    # ---------------- Cross-validation with best model ----------------
    log("\n[INFO] Cross-validation (5-fold) with best model...")
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)

    scores = cross_validate(
        best_clf,
        X,
        y,
        cv=outer_cv,
        scoring=["precision", "recall", "f1", "roc_auc"],
        n_jobs=-1,
    )

    log("\n[CV] Mean metrics (5-fold, best model):")
    log(f"  Precision: {scores['test_precision'].mean():.3f} "
        f"+/- {scores['test_precision'].std():.3f}")
    log(f"  Recall:    {scores['test_recall'].mean():.3f} "
        f"+/- {scores['test_recall'].std():.3f}")
    log(f"  F1:        {scores['test_f1'].mean():.3f} "
        f"+/- {scores['test_f1'].std():.3f}")
    log(f"  ROC-AUC:   {scores['test_roc_auc'].mean():.3f} "
        f"+/- {scores['test_roc_auc'].std():.3f}")

    # ---------------- Hold-out evaluation ----------------
    log("\n[INFO] Hold-out evaluation (20% test)...")

    Xtr, Xte, ytr, yte = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    best_clf.fit(Xtr, ytr)
    ypred = best_clf.predict(Xte)
    yprob = best_clf.predict_proba(Xte)[:, 1]

    log("\n[TEST] Confusion matrix:")
    log(str(confusion_matrix(yte, ypred)))

    log("\n[TEST] Classification report:")
    rep = classification_report(
        yte,
        ypred,
        target_names=["ok", "risco"],
        digits=3,
        zero_division=0,
    )
    log(rep)

    prec = precision_score(yte, ypred, zero_division=0)
    rec = recall_score(yte, ypred, zero_division=0)
    f1 = f1_score(yte, ypred, zero_division=0)
    try:
        auc = roc_auc_score(yte, yprob)
    except Exception:
        auc = float("nan")

    log("[TEST] Aggregated metrics:")
    log(f"  Precision: {prec:.3f}")
    log(f"  Recall:    {rec:.3f}")
    log(f"  F1:        {f1:.3f}")
    log(f"  ROC-AUC:   {auc:.3f}" if np.isfinite(auc) else "  ROC-AUC: not available")

    # ---------------- Feature importance (from RF) ----------------
    try:
        rf = best_clf.named_steps["rf"]
        importances = rf.feature_importances_
        log("\n[INFO] Feature importances (RF):")
        for name, imp in sorted(zip(FEATS, importances), key=lambda x: -x[1]):
            log(f"  {name}: {imp:.3f}")
    except Exception:
        log("\n[WARN] Could not extract feature importances from model.")

    # ---------------- Save model and report ----------------
    dump(best_clf, OUT_MODEL)
    log(f"\n[OK] Right hand model saved to: {OUT_MODEL}")

    report_text = "\n".join(lines)
    OUT_REPORT.write_text(report_text, encoding="utf-8")
    print(f"[OK] Training report saved to: {OUT_REPORT}")


if __name__ == "__main__":
    main()