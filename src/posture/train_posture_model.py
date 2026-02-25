# src/posture/train_posture_model.py
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, train_test_split, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)
from joblib import dump

from src.config import ROOT


# ---------------- PATHS ----------------
DATA = ROOT / "data" / "posture_samples.csv"
OUT  = ROOT / "outputs" / "posture_model_test.pkl"
OUT.parent.mkdir(parents=True, exist_ok=True)

# ---------------- FEATURES / LABEL ----------------
FEATS = ["trunk_deg", "shoulder_deg", "head_deg"]
LABEL_CANDIDATES = ["posture_rule_label", "label", "posture_label"]


def pick_label_col(df: pd.DataFrame) -> str:
    for c in LABEL_CANDIDATES:
        if c in df.columns:
            return c
    raise KeyError(f"Não encontrei coluna de label. Colunas disponíveis: {df.columns.tolist()}")


def coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    # "12,34" -> "12.34" -> float
    for c in cols:
        df[c] = df[c].astype(str).str.replace(",", ".", regex=False)
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def main():
    print(f"[INFO] A carregar dados de: {DATA}")
    if not DATA.exists():
        print(f"[ERRO] Dataset de postura não encontrado: {DATA}")
        return

    df = pd.read_csv(DATA, sep=";")
    df.columns = [c.strip() for c in df.columns]
    df = df.replace([np.inf, -np.inf], np.nan)

    # label
    label_col = pick_label_col(df)
    print(f"[INFO] Coluna de label detectada: {label_col}")

    # validar colunas
    missing = [c for c in FEATS if c not in df.columns]
    if missing:
        print("[ERRO] Faltam features no CSV:", missing)
        print("  Colunas disponíveis:", df.columns.tolist())
        return

    # converter números
    df = coerce_numeric(df, FEATS + [label_col])

    # tempo (opcional)
    if "_time" in df.columns:
        df["_time"] = pd.to_datetime(df["_time"], errors="coerce")

    # limpar linhas incompletas
    df = df.dropna(subset=FEATS + [label_col]).copy()
    if df.empty:
        print("[ERRO] Dataset vazio após limpeza.")
        return

    # y multiclasse 0/1/2
    y = df[label_col].astype(int).values
    X = df[FEATS].values

    # garantir apenas 0/1/2 (se vierem coisas estranhas)
    df_valid = (y >= 0) & (y <= 2)
    y = y[df_valid]
    X = X[df_valid]

    counts = pd.Series(y).value_counts().sort_index()
    print(f"[INFO] Nº total de amostras: {len(y)}")
    print("[INFO] Distribuição classes (0=normal, 1=risco, 2=má):")
    print(counts)

    if counts.shape[0] < 2:
        print("[ERRO] Só existe 1 classe no dataset. Precisas de variedade (0/1/2).")
        return

    # Modelo (multiclasse)
    clf = RandomForestClassifier(
        n_estimators=600,
        max_depth=None,
        min_samples_leaf=3,
        class_weight="balanced_subsample",  # ajuda no desbalanceamento 0/1/2
        random_state=42,
        n_jobs=-1,
    )

    # CV (macro métricas)
    print("\n[INFO] Validação cruzada 5-fold (macro)...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scores = cross_validate(
        clf, X, y, cv=cv,
        scoring={
            "precision_macro": "precision_macro",
            "recall_macro": "recall_macro",
            "f1_macro": "f1_macro",
            "f1_weighted": "f1_weighted",
        },
        n_jobs=-1,
        return_train_score=False,
    )

    print("\n[CV] Média (± desvio) das métricas:")
    for k in ["test_precision_macro", "test_recall_macro", "test_f1_macro", "test_f1_weighted"]:
        m = scores[k].mean()
        s = scores[k].std()
        name = k.replace("test_", "").upper()
        print(f"  {name:18s}: {m:.3f} ± {s:.3f}")

    # Hold-out final
    print("\n[INFO] Hold-out final (20% teste)")
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    clf.fit(Xtr, ytr)
    ypred = clf.predict(Xte)

    print("\n[TEST] Matriz de confusão (linhas=real, colunas=pred):")
    print(confusion_matrix(yte, ypred, labels=[0, 1, 2]))

    print("\n[TEST] Classification Report:")
    print(classification_report(
        yte, ypred,
        labels=[0, 1, 2],
        target_names=["normal", "risco", "má"],
        digits=3,
        zero_division=0
    ))

    print("[TEST] Métricas agregadas:")
    print("  Precisão (macro):", precision_score(yte, ypred, average="macro", zero_division=0))
    print("  Revocação (macro):", recall_score(yte, ypred, average="macro", zero_division=0))
    print("  F1 (macro):", f1_score(yte, ypred, average="macro", zero_division=0))
    print("  F1 (weighted):", f1_score(yte, ypred, average="weighted", zero_division=0))

    payload = {
        "model": clf,
        "features": FEATS,
        "label_col": label_col,
        "classes": [0, 1, 2],
        "class_names": ["normal", "risco", "má"],
        "note": "Postura multiclasse 0/1/2 (normal/risco/má) com RandomForest.",
    }
    dump(payload, OUT)
    print(f"\n[OK] Modelo de postura (3 classes) guardado em: {OUT}")


if __name__ == "__main__":
    main()
