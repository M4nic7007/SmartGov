from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from joblib import dump

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "posture_samples.csv"
OUT  = ROOT / "outputs" / "posture_model.pkl"
OUT.parent.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_csv(DATA)
    df = df[df["label"].isin([1,2])].copy()
    X = df[["trunk_deg","shoulder_deg","head_deg"]].astype(float).values
    y = (df["label"].values == 2).astype(int)  # 1=má postura

    pipe_lr = Pipeline([("scaler", StandardScaler()),
                        ("clf", LogisticRegression(max_iter=500, class_weight="balanced"))])
    pipe_rf = Pipeline([("scaler", StandardScaler()),
                        ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42))])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    f1_lr = cross_val_score(pipe_lr, X, y, cv=cv, scoring="f1").mean()
    f1_rf = cross_val_score(pipe_rf, X, y, cv=cv, scoring="f1").mean()
    best = pipe_rf if f1_rf >= f1_lr else pipe_lr
    model_name = "RandomForest" if best is pipe_rf else "LogReg"

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    best.fit(Xtr, ytr); ypred = best.predict(Xte)

    print(f"[CV] F1(LogReg)={f1_lr:.3f} | F1(RF)={f1_rf:.3f} -> {model_name}")
    print(classification_report(yte, ypred, target_names=["boa","má"], digits=3))
    print("Precisao:", precision_score(yte, ypred, zero_division=0))
    print("Revocacao:", recall_score(yte, ypred, zero_division=0))
    print("F1:", f1_score(yte, ypred, zero_division=0))

    dump(best, OUT)
    print(f"[OK] Modelo guardado em {OUT}")

if __name__ == "__main__":
    main()
