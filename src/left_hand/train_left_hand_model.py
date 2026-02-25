# src/left_hand/train_left_hand_model.py

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    StratifiedKFold,
    train_test_split,
    RandomizedSearchCV,
    cross_validate,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from joblib import dump

from src.config import ROOT


# ---------------- Paths ----------------
DATA = ROOT / "data" / "hand_left_samples.csv"
OUT_MODEL = ROOT / "outputs" / "hand_left_model_test.pkl"
OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)

# ---------------- Features ----------------
FEATS = [
    "wrist_ext",
    "ulnar_dev",
    "finger_spread",
    "speed",
    "ext_mean_1s",
    "speed_mean_1s",
    "rest_ratio",
]

LABEL_CANDIDATES = [
    "hand_rule_label",
    "left_hand_rule_label",
    "label",
]


def pick_label_col(df: pd.DataFrame) -> str:
    for c in LABEL_CANDIDATES:
        if c in df.columns:
            return c
    raise KeyError(f"Não encontrei coluna de label. Colunas disponíveis: {df.columns.tolist()}")


def coerce_numeric(df: pd.DataFrame, cols: list[str]) -> None:
    for c in cols:
        df[c] = (
            df[c]
            .astype(str)
            .str.replace(",", ".", regex=False)
        )
        df[c] = pd.to_numeric(df[c], errors="coerce")


def temporal_train_test_split(df: pd.DataFrame, test_size: float = 0.2):
    """
    Split por tempo: treino = primeiros (1-test_size), teste = últimos test_size.
    Assume df já ordenado por _time.
    """
    n = len(df)
    cut = int(np.floor(n * (1.0 - test_size)))
    df_tr = df.iloc[:cut].copy()
    df_te = df.iloc[cut:].copy()
    return df_tr, df_te


def main():
    print(f"[INFO] A carregar dados de: {DATA}")

    if not DATA.exists():
        print("[ERRO] Dataset da mão esquerda não encontrado. Recolhe/exporta primeiro.")
        return

    # CSVs normalmente com ';'
    df = pd.read_csv(DATA, sep=";")
    df.columns = [c.strip() for c in df.columns]
    df = df.replace([np.inf, -np.inf], np.nan)

    # tempo
    has_time = "_time" in df.columns
    if has_time:
        df["_time"] = pd.to_datetime(df["_time"], errors="coerce")

    # label
    label_col = pick_label_col(df)
    print(f"[INFO] Coluna de label detectada: {label_col}")

    # validar features
    missing = [c for c in FEATS if c not in df.columns]
    if missing:
        print("[ERRO] Faltam features no CSV:", missing)
        print("  Colunas disponíveis:", df.columns.tolist())
        return

    # converter números (features + label)
    coerce_numeric(df, FEATS + [label_col])

    # limpar
    keep_cols = FEATS + [label_col] + (["_time"] if has_time else [])
    df = df[keep_cols].dropna(subset=FEATS + [label_col]).copy()
    if df.empty:
        print("[ERRO] Dataset vazio após limpeza.")
        return

    # garantir apenas 0/1/2
    df[label_col] = df[label_col].astype(int)
    df = df[(df[label_col] >= 0) & (df[label_col] <= 2)].copy()
    if df.empty:
        print("[ERRO] Dataset vazio após filtrar labels 0/1/2.")
        return

    # ordenar por tempo (para split temporal)
    if has_time:
        df = df.sort_values("_time").reset_index(drop=True)

    y_all = df[label_col].values
    X_all = df[FEATS].values

    counts_all = pd.Series(y_all).value_counts().sort_index()
    print(f"[INFO] Nº total de amostras: {len(y_all)}")
    print("[INFO] Distribuição classes (0=normal, 1=risco, 2=má):")
    print(counts_all)

    if counts_all.shape[0] < 2:
        print("[ERRO] Só existe 1 classe. Precisas de variedade (0/1/2).")
        return

    # ---------------- Base model ----------------
    base_rf = RandomForestClassifier(
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )

    # ---------------- Hyperparameter search ----------------
    print("\n[INFO] RandomizedSearchCV (5-fold, scoring=f1_macro)...")

    param_distributions = {
        "n_estimators": [300, 500, 700, 900],
        "max_depth": [None, 10, 14, 18, 22],
        "min_samples_leaf": [1, 2, 3, 5],
        "min_samples_split": [2, 4, 6, 10],
        "max_features": ["sqrt", "log2", 0.5, 0.8],
    }

    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        estimator=base_rf,
        param_distributions=param_distributions,
        n_iter=20,
        scoring="f1_macro",
        cv=inner_cv,
        n_jobs=-1,
        verbose=2,
        random_state=42,
    )

    search.fit(X_all, y_all)

    print("\n[INFO] Melhores hiperparâmetros:")
    print(search.best_params_)
    print(f"[INFO] Melhor f1_macro CV: {search.best_score_:.3f}")

    best_clf = search.best_estimator_

    # ---------------- Cross-validation (macro) ----------------
    print("\n[INFO] Validação cruzada 5-fold (macro) com o melhor modelo...")
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)

    scores = cross_validate(
        best_clf,
        X_all,
        y_all,
        cv=outer_cv,
        scoring={
            "precision_macro": "precision_macro",
            "recall_macro": "recall_macro",
            "f1_macro": "f1_macro",
            "f1_weighted": "f1_weighted",
        },
        n_jobs=-1,
    )

    print("\n[CV] Média (± desvio) das métricas:")
    for k in ["test_precision_macro", "test_recall_macro", "test_f1_macro", "test_f1_weighted"]:
        m = scores[k].mean()
        s = scores[k].std()
        name = k.replace("test_", "").upper()
        print(f"  {name:18s}: {m:.3f} ± {s:.3f}")

    # ---------------- Hold-out (TEMPORAL) ----------------
    print("\n[INFO] Hold-out final (20% teste) — split temporal (últimos 20%)")

    if has_time:
        df_tr, df_te = temporal_train_test_split(df, test_size=0.2)
        Xtr = df_tr[FEATS].values
        ytr = df_tr[label_col].values
        Xte = df_te[FEATS].values
        yte = df_te[label_col].values
    else:
        print("[WARN] CSV sem _time -> a usar split aleatório (stratified).")
        Xtr, Xte, ytr, yte = train_test_split(
            X_all,
            y_all,
            test_size=0.2,
            stratify=y_all,
            random_state=42,
        )

    print("[INFO] Distribuição no TREINO:")
    print(pd.Series(ytr).value_counts().sort_index())
    print("[INFO] Distribuição no TESTE:")
    print(pd.Series(yte).value_counts().sort_index())

    best_clf.fit(Xtr, ytr)
    ypred = best_clf.predict(Xte)

    print("\n[TEST] Matriz de confusão (linhas=real, colunas=pred) [0,1,2]:")
    print(confusion_matrix(yte, ypred, labels=[0, 1, 2]))

    print("\n[TEST] Classification Report:")
    print(classification_report(
        yte, ypred,
        labels=[0, 1, 2],
        target_names=["normal", "risco", "má"],
        digits=3,
        zero_division=0
    ))

    print("[TEST] Métricas agregadas (macro):")
    print("  Precisão:", precision_score(yte, ypred, average="macro", zero_division=0))
    print("  Revocação:", recall_score(yte, ypred, average="macro", zero_division=0))
    print("  F1:", f1_score(yte, ypred, average="macro", zero_division=0))
    print("  F1 (weighted):", f1_score(yte, ypred, average="weighted", zero_division=0))

    # ---------------- Feature importance ----------------
    try:
        importances = best_clf.feature_importances_
        print("\n[INFO] Importância das features (RF):")
        for name, imp in sorted(zip(FEATS, importances), key=lambda x: -x[1]):
            print(f"  {name}: {imp:.3f}")
    except Exception:
        print("\n[WARN] Não foi possível extrair importâncias das features.")

    # ---------------- Save payload ----------------
    payload = {
        "model": best_clf,
        "features": FEATS,
        "label_col": label_col,
        "classes": [0, 1, 2],
        "class_names": ["normal", "risco", "má"],
        "note": "Mão esquerda multiclasse 0/1/2 com RandomForest + RandomizedSearchCV (f1_macro). Hold-out temporal (últimos 20%).",
        "time_split": bool(has_time),
    }

    dump(payload, OUT_MODEL)
    print(f"\n[OK] Modelo da mão esquerda guardado em: {OUT_MODEL}")


if __name__ == "__main__":
    main()
