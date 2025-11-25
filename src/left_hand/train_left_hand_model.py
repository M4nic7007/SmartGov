# src/left_hand/train_left_hand_model.py
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from joblib import dump

ROOT  = Path(__file__).resolve().parents[2]
DATA  = ROOT / "data" / "hand_left_samples.csv"
MODEL = ROOT / "outputs" / "hand_left_model.pkl"

FEATS = [
    "wrist_ext","ulnar_dev","finger_spread","speed",
    "ext_mean_1s","speed_mean_1s","rest_ratio"
]


def main():
    if not DATA.exists():
        raise SystemExit(f"Ficheiro de dados nao encontrado: {DATA}")

    df = pd.read_csv(DATA)

    # apenas linhas etiquetadas
    df = df[df["label"].isin([1, 2])].copy()
    if df.empty:
        raise SystemExit("Sem amostras com label 1/2 para treinar (mao esquerda).")

    X = df[FEATS].values
    y = (df["label"] == 2).astype(int)   # 1=OK -> 0 ; 2=RISCO -> 1

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        class_weight="balanced",
    )
    clf.fit(X_tr, y_tr)

    y_pred = clf.predict(X_te)
    print("=== Confusion Matrix (mao esquerda) ===")
    print(confusion_matrix(y_te, y_pred))
    print("\n=== Classification Report ===")
    print(classification_report(y_te, y_pred, digits=3))

    MODEL.parent.mkdir(parents=True, exist_ok=True)
    dump(clf, MODEL)
    print(f"[OK] Modelo mao esquerda gravado em: {MODEL}")


if __name__ == "__main__":
    main()
