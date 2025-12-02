import cv2, argparse
from pathlib import Path
from joblib import load
from collections import deque
from src.fatigue_module import FatigueAnalyzer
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

def open_source(camera: int = CAMERA_FACE, video: str | None = None,
                width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT):
    if video:
        cap = cv2.VideoCapture(video)
    else:
        cap = cv2.VideoCapture(camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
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

    clf = load(MODEL)
    fat = FatigueAnalyzer(ear_thresh=args.ear)
    cap = open_source(args.camera, args.video, args.width, args.height)

    hist_ear, hist_closed = deque(), deque()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        import time
        t = time.time()

        face_lm, m = fat.process(frame)
        frame = fat.draw(frame, face_lm)

        if m:
            ear_mean = 0.5 * (m.ear_left + m.ear_right)
            hist_ear.append((t, ear_mean))
            hist_closed.append((t, m.eye_closed))

            while hist_ear and (t - hist_ear[0][0]) > max(args.win_perclos, args.win_stats):
                hist_ear.popleft()
            while hist_closed and (t - hist_closed[0][0]) > args.win_perclos:
                hist_closed.popleft()

            vals = [v for tt, v in hist_ear if (t - tt) <= args.win_stats]
            if len(vals) >= 2:
                mean_1s = sum(vals)/len(vals)
                std_1s = (sum((x-mean_1s)**2 for x in vals)/(len(vals)-1))**0.5
            else:
                mean_1s, std_1s = ear_mean, 0.0

            perclos = 0.0
            if len(hist_closed) >= 2:
                closed_time = 0.0
                prev_t, prev_c = hist_closed[0]
                for tt, cc in list(hist_closed)[1:]:
                    dt = tt - prev_t
                    if prev_c:
                        closed_time += dt
                    prev_t, prev_c = tt, cc
                span = hist_closed[-1][0] - hist_closed[0][0]
                if span > 0:
                    perclos = closed_time / span

            feats = [m.ear_left, m.ear_right, ear_mean, mean_1s, std_1s, perclos]
            pred = clf.predict([feats])[0]
            p_fat = float(clf.predict_proba([feats])[0,1]) if hasattr(clf, "predict_proba") else 0.0

            status = "FADIGA" if pred == 1 else "OK"
            color = (0,0,255) if pred == 1 else (0,160,0)
            put_text(frame, f"Face: {status} (p_fadiga={p_fat:.2f})", (10,30), bg=color)
            put_text(frame, f"EAR L/R: {m.ear_left:.2f}/{m.ear_right:.2f}  mean1s:{mean_1s:.2f} "
                             f"std1s:{std_1s:.2f}  PERCLOS:{perclos:.2f}", (10,60))
        else:
            put_text(frame, "Sem face detectada", (10,30), color=(0,0,255))

        cv2.imshow("SMART-GOV.HCA - Facial Model Runtime", frame)
        key = cv2.waitKey(1 if args.video is None else 20) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
