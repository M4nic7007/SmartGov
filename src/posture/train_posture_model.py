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

# ---------- Features (ALINHADO COM O CSV) ----------
FEATS = ["trunk_deg", "shoulder_deg", "head_deg"]


def main():
    print(f"[INFO] A carregar dados de: {DATA}")

    if not DATA.exists():
        print("[ERRO] Dataset de postura não encontrado. Recolhe dados primeiro.")
        return

    df = pd.read_csv(DATA)

    # ---------- Validar colunas ----------
    missing = [c for c in (FEATS + ["label"]) if c not in df.columns]
    if missing:
        print("[ERRO] O CSV não tem as colunas esperadas:")
        print("  Em falta:", missing)
        print("  Colunas disponíveis:", df.columns.tolist())
        return

    # ---------- Filtrar labels válidos ----------
    df = df[df["label"].isin([1, 2])].copy()

    # Remover linhas incompletas
    df = df.dropna(subset=FEATS + ["label"])
    if df.empty:
        print("[ERRO] Dataset sem linhas válidas após filtrar/limpar.")
        return

    # Garantir floats
    for c in FEATS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=FEATS)
    if df.empty:
        print("[ERRO] Dataset sem linhas válidas após converter features para float.")
        return

    # y: 1 = má postura | 0 = ok
    y = (df["label"].values == 2).astype(int)
    X = df[FEATS].values

    print(f"[INFO] Nº de amostras: {len(df)}")
    print("[INFO] Distribuição classes (0=OK, 1=MÁ POSTURA):")
    print(pd.Series(y).value_counts())

    # Se só houver 1 classe, não dá para treinar decentemente
    if len(set(y.tolist())) < 2:
        print("[ERRO] Só existe 1 classe no dataset. Precisas de exemplos de OK e MÁ postura.")
        return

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
    # CV só faz sentido se houver amostras suficientes por classe
    min_class = int(pd.Series(y).value_counts().min())
    n_splits = 5 if min_class >= 5 else (3 if min_class >= 3 else 0)

    if n_splits >= 3:
        print(f"\n[INFO] Validação cruzada ({n_splits}-fold)...")
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

        scores = cross_validate(
            clf, X, y,
            cv=cv,
            scoring=["precision", "recall", "f1", "roc_auc"],
            n_jobs=-1,
        )

        print(f"\n[CV] Métricas médias ({n_splits}-fold):")
        print(f"  Precisão:  {scores['test_precision'].mean():.3f}")
        print(f"  Revocação: {scores['test_recall'].mean():.3f}")
        print(f"  F1:        {scores['test_f1'].mean():.3f}")
        print(f"  ROC-AUC:   {scores['test_roc_auc'].mean():.3f}")
    else:
        print("\n[WARN] Dataset muito pequeno por classe -> a saltar validação cruzada.")

    # ---------- Hold-out ----------
    print("\n[INFO] Hold-out final (20% teste)...")

    Xtr, Xte, ytr, yte = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    clf.fit(Xtr, ytr)
    ypred = clf.predict(Xte)

    yprob = None
    if hasattr(clf, "predict_proba"):
        yprob = clf.predict_proba(Xte)[:, 1]

    print("\n[TEST] Matriz de confusão:")
    print(confusion_matrix(yte, ypred))

    print("\n[TEST] Classification Report:")
    print(classification_report(yte, ypred, target_names=["ok", "má"], digits=3))

    print("[TEST] Métricas agregadas:")
    print("  Precisão:", precision_score(yte, ypred, zero_division=0))
    print("  Revocação:", recall_score(yte, ypred, zero_division=0))
    print("  F1:", f1_score(yte, ypred, zero_division=0))
    if yprob is not None:
        try:
            print("  ROC-AUC:", roc_auc_score(yte, yprob))
        except Exception:
            print("  ROC-AUC: não disponível (classes insuficientes no teste).")
    else:
        print("  ROC-AUC: não disponível (modelo sem probabilidade).")

    # ---------- Guardar modelo ----------
    dump(clf, OUT)
    print(f"\n[OK] Modelo de postura guardado em: {OUT}")


if __name__ == "__main__":
    main()
