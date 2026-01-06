import cv2
import time
import argparse
from pathlib import Path
from joblib import load

from src.fatigue_module import FatigueAnalyzer, FatigueState, fatigue_row
from src.config import (
    CAMERA_FACE, FRAME_WIDTH, FRAME_HEIGHT,
    EAR_THRESHOLD, WIN_PERCLOS, WIN_STATS
)

ROOT  = Path(__file__).resolve().parents[2]
MODEL = ROOT / "outputs" / "facial_model.pkl"
FEAT_NAMES = ["ear_left","ear_right","ear_mean","ear_mean_1s","ear_std_1s","perclos_3s"]


def put_text(img, txt, org, scale=0.6, color=(255,255,255), bg=(0,0,0)):
    (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x-2, y-h-6), (x+w+2, y+4), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def open_source(camera: int, video: str | None, width: int, height: int):
    if video:
        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            print(f"[ERRO] Não foi possível abrir vídeo '{video}'.")
            return None
        return cap

    cap = cv2.VideoCapture(camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print(f"[ERRO] Não foi possível abrir câmara {camera}.")
        return None
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=CAMERA_FACE)
    ap.add_argument("--video", type=str, default=None)
    ap.add_argument("--width", type=int, default=FRAME_WIDTH)
    ap.add_argument("--height", type=int, default=FRAME_HEIGHT)
    ap.add_argument("--ear", type=float, default=EAR_THRESHOLD)
    ap.add_argument("--win_perclos", type=float, default=WIN_PERCLOS)
    ap.add_argument("--win_stats", type=float, default=WIN_STATS)
    args = ap.parse_args()

    if not MODEL.exists():
        print(f"[ERRO] Modelo facial não encontrado em {MODEL}")
        return

    clf = load(MODEL)
    fat = FatigueAnalyzer(ear_thresh=args.ear)
    state = FatigueState(win_1s=args.win_stats, win_3s=args.win_perclos)

    cap = open_source(args.camera, args.video, args.width, args.height)
    if cap is None:
        return

    print("[INFO] A correr modelo facial... (q para sair)")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        ts = int(time.time())

        face_lm, m = fat.process(frame)
        frame = fat.draw(frame, face_lm)

        # row com o mesmo core (CSV/Influx)
        row = fatigue_row(ts, m, state)

        # se não há face, mostramos aviso e seguimos
        if face_lm is None:
            put_text(frame, "Sem face detectada", (10, 30), color=(0,0,255))
            cv2.imshow("SMART-GOV.HCA - Facial Model Runtime", frame)
            key = cv2.waitKey(1 if args.video is None else 20) & 0xFF
            if key == ord("q"):
                break
            continue

        feats = [row[k] for k in FEAT_NAMES]

        pred = int(clf.predict([feats])[0])
        p_fat = float(clf.predict_proba([feats])[0, 1]) if hasattr(clf, "predict_proba") else 0.0

        status = "FADIGA" if pred == 1 else "OK"
        bg = (0, 0, 255) if pred == 1 else (0, 160, 0)

        put_text(frame, f"Face: {status} (p_fadiga={p_fat:.2f})", (10, 30), bg=bg)
        put_text(
            frame,
            f"EAR L/R: {row['ear_left']:.2f}/{row['ear_right']:.2f}  "
            f"mean1s:{row['ear_mean_1s']:.2f}  std1s:{row['ear_std_1s']:.2f}  "
            f"PERCLOS:{row['perclos_3s']:.2f}",
            (10, 60)
        )

        cv2.imshow("SMART-GOV.HCA - Facial Model Runtime", frame)
        key = cv2.waitKey(1 if args.video is None else 20) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Terminou run_facial_model.")


if __name__ == "__main__":
    main()
