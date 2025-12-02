# src/posture/train_posture_model.py
from pathlib import Path
import pandas as pd

from sklearn.model_selection import StratifiedKFold, train_test_split, cross_validate
from sklearn.ensemble import RandomForestClassifier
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


# ---------- Caminhos ----------
DATA = ROOT / "data" / "posture_samples.csv"
OUT  = ROOT / "outputs" / "posture_model.pkl"
OUT.parent.mkdir(parents=True, exist_ok=True)

# ---------- Features ----------
FEATS = ["trunk_inclination_deg", "shoulder_alignment_deg", "head_tilt_deg"]


def main():

    print(f"[INFO] A carregar dados de: {DATA}")

    # ---------- Verificação de dataset ----------
    if not DATA.exists():
        print("[ERRO] Dataset de postura não encontrado. Recolhe dados primeiro.")
        return

    df = pd.read_csv(DATA)

    # Usar apenas labels válidos (1=OK, 2=MÁ POSTURA)
    df = df[df["label"].isin([1, 2])].copy()
    df = df.dropna(subset=FEATS + ["label"])

    if df.empty:
        print("[ERRO] Dataset sem linhas válidas.")
        return

    # Garantir floats
    for c in FEATS:
        df[c] = df[c].astype(float)

    # y: 1 = má postura | 0 = ok
    y = (df["label"].values == 2).astype(int)
    X = df[FEATS].values

    print(f"[INFO] Nº de amostras: {len(df)}")
    print(f"[INFO] Distribuição classes (0=OK, 1=MÁ POSTURA):")
    print(pd.Series(y).value_counts())

    # ---------- Modelo ----------
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    # ---------- Validação cruzada ----------
    print("\n[INFO] Validação cruzada (5-fold)...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scores = cross_validate(
        clf, X, y,
        cv=cv,
        scoring=["precision", "recall", "f1", "roc_auc"],
        n_jobs=-1,
    )

    print("\n[CV] Métricas médias (5-fold):")
    print(f"  Precisão:  {scores['test_precision'].mean():.3f}")
    print(f"  Revocação: {scores['test_recall'].mean():.3f}")
    print(f"  F1:        {scores['test_f1'].mean():.3f}")
    print(f"  ROC-AUC:   {scores['test_roc_auc'].mean():.3f}")

    # ---------- Hold-out ----------
    print("\n[INFO] Hold-out final (20% teste)...")

    Xtr, Xte, ytr, yte = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    clf.fit(Xtr, ytr)
    ypred = clf.predict(Xte)
    yprob = clf.predict_proba(Xte)[:, 1]

    print("\n[TEST] Matriz de confusão:")
    print(confusion_matrix(yte, ypred))

    print("\n[TEST] Classification Report:")
    print(classification_report(yte, ypred, target_names=["ok", "má"], digits=3))

    print("[TEST] Métricas agregadas:")
    print("  Precisão:", precision_score(yte, ypred, zero_division=0))
    print("  Revocação:", recall_score(yte, ypred, zero_division=0))
    print("  F1:", f1_score(yte, ypred, zero_division=0))

    try:
        print("  ROC-AUC:", roc_auc_score(yte, yprob))
    except:
        print("  ROC-AUC: não disponível (classes insuficientes).")

    # ---------- Guardar modelo ----------
    dump(clf, OUT)
    print(f"\n[OK] Modelo de postura guardado em: {OUT}")


if __name__ == "__main__":
    main()
