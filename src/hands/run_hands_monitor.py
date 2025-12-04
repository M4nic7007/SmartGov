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
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=CAMERA_HANDS)
    ap.add_argument("--width",  type=int, default=FRAME_WIDTH)
    ap.add_argument("--height", type=int, default=FRAME_HEIGHT)
    args = ap.parse_args()

    cap = open_cam(args.camera, args.width, args.height)

    # Carregar modelos
    clf_left  = load(MODEL_LEFT)
    clf_right = load(MODEL_RIGHT)

    # Analisador
    hand = HandAnalyzer(mirror=True, auto_swap=True)

    # Histórico para médias móveis
    hist = {
        "Left":  {"ext": deque(), "spd": deque(), "rest": deque()},
        "Right": {"ext": deque(), "spd": deque(), "rest": deque()}
    }

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[WARN] Falha ao ler frame.")
            break

        t = time.time()

        obs_list = hand.process(frame)
        frame = hand.draw(frame, obs_list)

        y0 = 30  # posição inicial texto

        for side in ["Left", "Right"]:
            obs = [o for o in obs_list if o.handedness == side]
            if not obs:
                put_text(frame, f"Sem mao {side.lower()} detetada", (10, y0), color=(0,0,255))
                y0 += 28
                continue

            obs = obs[0]
            m = obs.metrics

            # Atualizar histórico
            hist[side]["ext"].append((t, m.wrist_ext_deg))
            hist[side]["spd"].append((t, m.speed_px))
            hist[side]["rest"].append((t, m.speed_px < TH_SPEED_REST))

            # limpar histórico > 1 segundo
            for key in ["ext", "spd", "rest"]:
                while hist[side][key] and (t - hist[side][key][0][0]) > 1.0:
                    hist[side][key].popleft()

            # médias
            ext_mean = sum(v for _, v in hist[side]["ext"]) / max(1, len(hist[side]["ext"]))
            spd_mean = sum(v for _, v in hist[side]["spd"]) / max(1, len(hist[side]["spd"]))
            rest_ratio = sum(1 for _, r in hist[side]["rest"] if r) / max(1, len(hist[side]["rest"]))

            feats = [
                m.wrist_ext_deg,
                m.ulnar_dev_deg,
                m.finger_spread,
                m.speed_px,
                ext_mean,
                spd_mean,
                rest_ratio
            ]

            clf = clf_left if side == "Left" else clf_right
            pred = clf.predict([feats])[0]
            p_risk = clf.predict_proba([feats])[0, 1] if hasattr(clf, "predict_proba") else 0.0

            status = f"{side}: {'RISCO' if pred==1 else 'OK'} (p={p_risk:.2f})"
            color  = (0,0,255) if pred==1 else (0,160,0)

            put_text(frame, status, (10, y0), bg=color)
            y0 += 28

            put_text(
                frame,
                f"Ext:{m.wrist_ext_deg:.0f}° Ulnar:{m.ulnar_dev_deg:.0f}° Vel:{m.speed_px:.0f}px/s Rep:{rest_ratio:.2f}",
                (10, y0)
            )
            y0 += 28

        cv2.imshow("SMART-GOV.HCA - Mãos (Esquerda + Direita)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
