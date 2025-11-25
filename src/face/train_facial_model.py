from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from joblib import dump


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "facial_samples.csv"
OUT  = ROOT / "outputs" / "facial_model.pkl"
OUT.parent.mkdir(parents=True, exist_ok=True)

FEATS = ["ear_left","ear_right","ear_mean","ear_mean_1s","ear_std_1s","perclos_3s"]

def main():
    df = pd.read_csv(DATA)
    df = df[df["label"].isin([1,2])].copy()
    y = (df["label"].values == 2).astype(int)  # 1 = fadiga
    X = df[FEATS].astype(float).values

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=300, max_depth=None, class_weight="balanced", random_state=42
        ))
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    f1 = cross_val_score(pipe, X, y, cv=cv, scoring="f1").mean()

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipe.fit(Xtr, ytr)
    ypred = pipe.predict(Xte)

    print(f"[CV] F1(RF)={f1:.3f}")
    print(classification_report(yte, ypred, target_names=["ok","fadiga"], digits=3))
    print("Precisao:", precision_score(yte, ypred, zero_division=0))
    print("Revocacao:", recall_score(yte, ypred, zero_division=0))
    print("F1:", f1_score(yte, ypred, zero_division=0))

    dump(pipe, OUT)
    print(f"[OK] Modelo guardado em {OUT}")

if __name__ == "__main__":
    main()
