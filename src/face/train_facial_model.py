# src/face/train_facial_model.py
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score
)
from joblib import dump

from src.config import ROOT


DATA = ROOT / "data" / "facial_samples.csv"
OUT  = ROOT / "outputs" / "facial_model_teste.pkl"
OUT.parent.mkdir(parents=True, exist_ok=True)

# ✅ FEATURES reais (sem leakage)
CANDIDATE_FEATS = [
    "ear_left", "ear_right", "ear_mean",
    "perclos_3s",
    # se um dia adicionares ao CSV, podes ligar:
    # "ear_mean_1s", "ear_std_1s",
]

LABEL_CANDIDATES = ["fatigue_rule_label", "label", "fatigue_label"]


def _pick_label_col(df: pd.DataFrame) -> str:
    for c in LABEL_CANDIDATES:
        if c in df.columns:
            return c
    raise KeyError(f"Não encontrei coluna de label. Colunas disponíveis: {df.columns.tolist()}")


def _coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        df[c] = df[c].astype(str).str.replace(",", ".", regex=False)
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _choose_threshold(y_true: np.ndarray, y_prob: np.ndarray):
    thresholds = np.linspace(0.05, 0.95, 19)
    best_t, best_f1 = 0.5, -1.0
    best = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        p = precision_score(y_true, y_pred, zero_division=0)
        r = recall_score(y_true, y_pred, zero_division=0)
        f = f1_score(y_true, y_pred, zero_division=0)
        if f > best_f1:
            best_f1 = f
            best_t = float(t)
            best = {"precision": float(p), "recall": float(r), "f1": float(f)}
    return best_t, best


def _time_block_splits(n: int, n_splits: int = 5, min_train_frac: float = 0.5):
    """
    Walk-forward simples:
      - treino cresce
      - teste é um bloco a seguir (sem baralhar)
    """
    n_splits = int(max(2, n_splits))
    min_train = int(max(1, n * float(min_train_frac)))
    remain = n - min_train
    if remain < n_splits:
        n_splits = max(2, remain)

    test_block = max(1, remain // n_splits)

    splits = []
    train_end = min_train
    for _ in range(n_splits):
        test_start = train_end
        test_end = min(n, test_start + test_block)
        if test_end - test_start < 1:
            break
        tr_idx = np.arange(0, train_end)
        te_idx = np.arange(test_start, test_end)
        splits.append((tr_idx, te_idx))
        train_end = test_end
        if train_end >= n - 1:
            break
    return splits


def main():
    print(f"[INFO] A carregar dados de: {DATA}")
    if not DATA.exists():
        print(f"[ERRO] Dataset não encontrado: {DATA}")
        return

    df = pd.read_csv(DATA, sep=";")  # mantém ; como tens usado
    df = df.replace([np.inf, -np.inf], np.nan)

    # opcional: ordenar por tempo se existir _time
    if "_time" in df.columns:
        df = df.sort_values("_time").reset_index(drop=True)

    label_col = _pick_label_col(df)
    feats = [c for c in CANDIDATE_FEATS if c in df.columns]
    if not feats:
        print(f"[ERRO] Nenhuma feature encontrada. Colunas disponíveis: {df.columns.tolist()}")
        return

    print(f"[INFO] Coluna de label: {label_col}")
    print(f"[INFO] Features usadas ({len(feats)}): {feats}")

    df = _coerce_numeric(df, feats + [label_col])
    df = df.dropna(subset=feats + [label_col]).copy()

    y_raw = df[label_col].astype(int).values
    uniq = sorted(pd.Series(y_raw).unique().tolist())

    # assume 0=OK, 1=FADIGA (teu caso)
    if set(uniq).issuperset({0, 1}):
        y = (y_raw == 1).astype(int)
        print("[INFO] Mapeamento: 0=OK, 1=FADIGA (label==1)")
    else:
        y = (y_raw >= 1).astype(int)
        print("[INFO] Mapeamento: 0=OK, 1=FADIGA (label>=1)")

    X = df[feats].values

    if pd.Series(y).nunique() < 2:
        print("[ERRO] Só existe 1 classe no dataset.")
        print(pd.Series(y).value_counts(dropna=False))
        return

    print(f"[INFO] Nº amostras: {len(df)}")
    print("[INFO] Distribuição (0=OK, 1=FADIGA):")
    print(pd.Series(y).value_counts())

    clf = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    # ---------------- CV temporal (walk-forward) ----------------
    print("\n[INFO] Validação temporal (walk-forward)...")
    splits = _time_block_splits(len(df), n_splits=5, min_train_frac=0.5)

    cv_rows = []
    for i, (tr, te) in enumerate(splits, 1):
        clf.fit(X[tr], y[tr])
        yprob = clf.predict_proba(X[te])[:, 1]
        ypred = (yprob >= 0.5).astype(int)

        p = precision_score(y[te], ypred, zero_division=0)
        r = recall_score(y[te], ypred, zero_division=0)
        f = f1_score(y[te], ypred, zero_division=0)

        roc = roc_auc_score(y[te], yprob) if len(np.unique(y[te])) > 1 else np.nan
        pr  = average_precision_score(y[te], yprob) if len(np.unique(y[te])) > 1 else np.nan

        cv_rows.append((p, r, f, roc, pr))
        print(f"  Fold {i}: Precisão={p:.3f} | Revocação={r:.3f} | F1={f:.3f} | ROC-AUC={roc:.3f} | PR-AUC={pr:.3f}")

    arr = np.array(cv_rows, dtype=float)
    if len(arr) > 0:
        print("\n[CV] Média:")
        print(f"  Precisão : {np.nanmean(arr[:,0]):.3f}")
        print(f"  Revocação: {np.nanmean(arr[:,1]):.3f}")
        print(f"  F1       : {np.nanmean(arr[:,2]):.3f}")
        print(f"  ROC-AUC  : {np.nanmean(arr[:,3]):.3f}")
        print(f"  PR-AUC   : {np.nanmean(arr[:,4]):.3f}")

    # ---------------- Hold-out temporal (últimos 20%) ----------------
    print("\n[INFO] Hold-out temporal (últimos 20% para teste)")
    n = len(df)
    cut = int(n * 0.8)
    Xtr, Xte = X[:cut], X[cut:]
    ytr, yte = y[:cut], y[cut:]

    clf.fit(Xtr, ytr)
    yprob = clf.predict_proba(Xte)[:, 1]

    best_t, best_m = _choose_threshold(yte, yprob)
    ypred = (yprob >= best_t).astype(int)

    print(f"\n[TEST] Threshold (max F1): {best_t:.2f}")
    print(f"  Precisão : {best_m['precision']:.3f}")
    print(f"  Revocação: {best_m['recall']:.3f}")
    print(f"  F1       : {best_m['f1']:.3f}")

    print("\n[TEST] Matriz de confusão:")
    print(confusion_matrix(yte, ypred))

    print("\n[TEST] Report:")
    print(classification_report(yte, ypred, target_names=["ok", "fadiga"], digits=3))

    print("[TEST] AUCs:")
    print(f"  ROC-AUC: {roc_auc_score(yte, yprob):.3f}")
    print(f"  PR-AUC : {average_precision_score(yte, yprob):.3f}")

    payload = {
        "model": clf,
        "features": feats,         # ✅ só features reais
        "label_col": label_col,
        "threshold": best_t,       # se quiseres usar no runtime
        "mapping_note": "0=ok, 1=fadiga (fatigue_rule_label==1)",
        "data_note": "frame-level; split temporal; sem p_fatigue nas features",
    }
    dump(payload, OUT)
    print(f"\n[OK] Modelo guardado em: {OUT}")


if __name__ == "__main__":
    main()
