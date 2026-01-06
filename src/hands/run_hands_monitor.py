# src/hands/run_hands_monitor.py
import cv2, time, argparse
from collections import deque
from pathlib import Path
from joblib import load

from src.hand_module import HandAnalyzer
from src.config import CAMERA_HANDS, FRAME_WIDTH, FRAME_HEIGHT, TH_SPEED_REST

ROOT = Path(__file__).resolve().parents[2]

MODEL_LEFT  = ROOT / "outputs" / "hand_left_model.pkl"
MODEL_RIGHT = ROOT / "outputs" / "hand_right_model.pkl"


def put_text(img, txt, org, scale=0.6, color=(255,255,255), bg=(0,0,0)):
    (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x-2, y-h-6), (x+w+2, y+4), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def open_cam(camera, width, height):
    cap = cv2.VideoCapture(camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir a câmara {camera}.")
    return cap


def rest_ratio_from_hist(hist_rest: deque) -> float:
    """hist_rest: deque[(t, is_rest)] -> ratio por TEMPO (igual collect/run)."""
    if len(hist_rest) < 2:
        return 0.0

    rest_time = 0.0
    pt, pr = hist_rest[0]
    for tt, rr in list(hist_rest)[1:]:
        dt = tt - pt
        if pr:
            rest_time += dt
        pt, pr = tt, rr

    span = hist_rest[-1][0] - hist_rest[0][0]
    if span <= 0:
        return 0.0
    return float(rest_time / span)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=CAMERA_HANDS)
    ap.add_argument("--width",  type=int, default=FRAME_WIDTH)
    ap.add_argument("--height", type=int, default=FRAME_HEIGHT)

    # alinhar com esquema
    ap.add_argument("--win_stats", type=float, default=1.0)   # médias 1s
    ap.add_argument("--win_rest",  type=float, default=10.0)  # repouso 10s
    ap.add_argument("--th_speed_rest", type=float, default=TH_SPEED_REST)

    ap.add_argument("--mirror", dest="mirror", action="store_true", default=True)
    ap.add_argument("--no-mirror", dest="mirror", action="store_false")
    ap.add_argument("--no-autoswap", dest="autoswap", action="store_false", default=True)
    args = ap.parse_args()

    cap = open_cam(args.camera, args.width, args.height)

    if not MODEL_LEFT.exists():
        raise RuntimeError(f"Modelo LEFT não encontrado: {MODEL_LEFT}")
    if not MODEL_RIGHT.exists():
        raise RuntimeError(f"Modelo RIGHT não encontrado: {MODEL_RIGHT}")

    clf_left  = load(MODEL_LEFT)
    clf_right = load(MODEL_RIGHT)

    hand = HandAnalyzer(mirror=args.mirror, auto_swap=args.autoswap)

    # Históricos alinhados: ext/spd usam win_stats e rest usa win_rest (por tempo)
    hist = {
        "Left":  {"ext": deque(), "spd": deque(), "rest": deque()},
        "Right": {"ext": deque(), "spd": deque(), "rest": deque()},
    }

    print("[INFO] A correr monitor de mãos (Left+Right)... (q para sair)")

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            print("[WARN] Falha ao ler frame.")
            break

        t = time.time()

        obs_list = hand.process(frame)
        frame = hand.draw(frame, obs_list)

        y0 = 30

        for side in ("Left", "Right"):
            obs = [o for o in obs_list if o.handedness == side]
            if not obs:
                put_text(frame, f"Sem mão {side.lower()} detetada", (10, y0), color=(0,0,255))
                y0 += 28
                continue

            m = obs[0].metrics

            # update hist
            hist[side]["ext"].append((t, m.wrist_ext_deg))
            hist[side]["spd"].append((t, m.speed_px))
            hist[side]["rest"].append((t, m.speed_px < args.th_speed_rest))

            # cortar ext/spd por win_stats
            for key in ("ext", "spd"):
                while hist[side][key] and (t - hist[side][key][0][0]) > args.win_stats:
                    hist[side][key].popleft()

            # cortar rest por win_rest
            while hist[side]["rest"] and (t - hist[side]["rest"][0][0]) > args.win_rest:
                hist[side]["rest"].popleft()

            # médias 1s
            ext_vals = [v for _, v in hist[side]["ext"]] or [m.wrist_ext_deg]
            spd_vals = [v for _, v in hist[side]["spd"]] or [m.speed_px]
            ext_mean_1s = float(sum(ext_vals) / len(ext_vals))
            spd_mean_1s = float(sum(spd_vals) / len(spd_vals))

            # rest_ratio 10s por tempo
            rest_ratio = rest_ratio_from_hist(hist[side]["rest"])

            feats = [
                m.wrist_ext_deg,
                m.ulnar_dev_deg,
                m.finger_spread,
                m.speed_px,
                ext_mean_1s,
                spd_mean_1s,
                rest_ratio,
            ]

            clf = clf_left if side == "Left" else clf_right
            pred = int(clf.predict([feats])[0])
            p_risk = float(clf.predict_proba([feats])[0, 1]) if hasattr(clf, "predict_proba") else 0.0

            status = f"{side}: {'RISCO' if pred==1 else 'OK'} (p={p_risk:.2f})"
            bg = (0,0,255) if pred==1 else (0,160,0)

            put_text(frame, status, (10, y0), bg=bg)
            y0 += 28

            put_text(
                frame,
                f"Ext:{m.wrist_ext_deg:.0f}°  Ulnar:{m.ulnar_dev_deg:.0f}°  "
                f"Vel:{m.speed_px:.0f}px/s  Rep:{rest_ratio:.2f}",
                (10, y0),
            )
            y0 += 28

        cv2.imshow("SMART-GOV.HCA - Mãos (Esquerda + Direita)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
