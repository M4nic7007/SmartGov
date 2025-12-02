import cv2, argparse
from pathlib import Path
from joblib import load
from src.pose_module import PoseAnalyzer
from src.config import CAMERA_POSTURE, FRAME_WIDTH, FRAME_HEIGHT

ROOT  = Path(__file__).resolve().parents[2]
MODEL = ROOT / "outputs" / "posture_model.pkl"

def put_text(img, txt, org, scale=0.6, color=(255,255,255), bg=(0,0,0)):
    (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x-2, y-h-6), (x+w+2, y+4), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

def open_source(camera: int = CAMERA_POSTURE, video: str | None = None,
                width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT):
    if video:
        return cv2.VideoCapture(video)

    cap = cv2.VideoCapture(camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=CAMERA_POSTURE)
    ap.add_argument("--video", type=str, default=None)
    ap.add_argument("--width", type=int, default=FRAME_WIDTH)
    ap.add_argument("--height", type=int, default=FRAME_HEIGHT)
    args = ap.parse_args()

    clf  = load(MODEL)
    pose = PoseAnalyzer()
    cap  = open_source(args.camera, args.video, args.width, args.height)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        out = pose.process(frame)
        frame = pose.draw(frame, out["landmarks"])

        if out["metrics"].valid:
            m = out["metrics"]
            feats = [[
                m.trunk_inclination_deg,
                m.shoulder_alignment_deg,
                m.head_tilt_deg
            ]]

            pred = clf.predict(feats)[0]
            p_bad = float(clf.predict_proba(feats)[0,1]) if hasattr(clf, "predict_proba") else 0.0

            status = "BAD" if pred == 1 else "GOOD"
            color  = (0,0,255) if pred == 1 else (0,200,0)

            put_text(frame, f"Posture: {status} (p_bad={p_bad:.2f})", (10,30), bg=color)
            put_text(
                frame,
                f"Tronco:{m.trunk_inclination_deg:.1f}  "
                f"Ombros:{m.shoulder_alignment_deg:.1f}  "
                f"Cabeca:{m.head_tilt_deg:.1f}",
                (10,60)
            )

        else:
            put_text(frame, "Sem landmarks de pose", (10,30), color=(0,0,255))

        cv2.imshow("SMART-GOV.HCA - Posture Model Runtime", frame)
        if cv2.waitKey(1 if args.video is None else 20) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destr
