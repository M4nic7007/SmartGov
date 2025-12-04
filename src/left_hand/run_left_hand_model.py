# src/left_hand/run_left_hand_model.py

import cv2, argparse, time
from collections import deque, defaultdict
from pathlib import Path
from joblib import load

from src.hand_module import HandAnalyzer
from src.config import (
    CAMERA_HANDS,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    TH_SPEED_REST,     # <-- IMPORTANTE
)

ROOT  = Path(__file__).resolve().parents[2]
MODEL = ROOT / "outputs" / "hand_left_model.pkl"

FEATS = [
    "wrist_ext","ulnar_dev","finger_spread","speed",
    "ext_mean_1s","speed_mean_1s","rest_ratio"
]


def put_text(img, txt, org, scale=0.6, color=(255,255,255), bg=(0,0,0)):
    (w,h),_ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x,y = org
    cv2.rectangle(img,(x-2,y-h-6),(x+w+2,y+4),bg,-1)
    cv2.putText(img,txt,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)


# --- abertura robusta (igual ao collect) ---
def try_open(index, width, height, backend, use_mjpg=True, warmup=20):
    import time
    api = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}.get(backend, cv2.CAP_ANY)
    cap = cv2.VideoCapture(index, api)

    if use_mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    ok_total = False
    for _ in range(warmup):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size and frame.mean() > 1.0:
            ok_total = True
            break
        time.sleep(0.02)

    if not ok_total:
        cap.release()
        return None

    return cap


def open_cam_auto(camera_arg, width, height):
    import itertools
    indices = [camera_arg] if camera_arg >= 0 else [0,1,2,3,4]
    for idx, backend, use_mjpg in itertools.product(indices, ["dshow","msmf"], [True, False]):
        cap = try_open(idx, width, height, backend, use_mjpg=use_mjpg)
        if cap is not None:
            print(f"[INFO] Câmara OK: index={idx} backend={backend} mjpg={use_mjpg}")
            return cap
    raise RuntimeError("Nenhuma combinacao index/backend/codec deu vídeo valido.")
# ----------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()

    # Defaults vêm do CONFIG.PY
    ap.add_argument("--camera", type=int, default=CAMERA_HANDS)
    ap.add_argument("--width", type=int, default=FRAME_WIDTH)
    ap.add_argument("--height", type=int, default=FRAME_HEIGHT)
    ap.add_argument("--mirror", dest="mirror", action="store_true", default=True)
    ap.add_argument("--no-mirror", dest="mirror", action="store_false")
    ap.add_argument("--no-autoswap", dest="autoswap", action="store_false", default=True)
    ap.add_argument("--win_stats", type=float, default=1.0)
    ap.add_argument("--win_rest", type=float, default=10.0)

    # <-- AQUI: th_speed_rest já vem do CONFIG
    ap.add_argument("--th_speed_rest", type=float, default=TH_SPEED_REST)

    args = ap.parse_args()

    clf = load(MODEL)
    cap = open_cam_auto(args.camera, args.width, args.height)

    hand = HandAnalyzer(mirror=args.mirror, auto_swap=args.autoswap)

    hist_ext   = defaultdict(deque)
    hist_speed = defaultdict(deque)
    hist_rest  = defaultdict(deque)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[WARN] Falha ao ler frame.")
            break

        t = time.time()
        obs_list = hand.process(frame)
        frame = hand.draw(frame, obs_list)

        y0 = 30
        left_obs = [o for o in obs_list if o.handedness == "Left"]

        if left_obs:
            obs = left_obs[0]
            m = obs.metrics
            side = "Left"

            hist_ext[side].append((t, m.wrist_ext_deg))
            hist_speed[side].append((t, m.speed_px))

            # <-- JÁ NÃO É 15 AQUI: usa args.th_speed_rest
            hist_rest[side].append((t, m.speed_px < args.th_speed_rest))

            while hist_ext[side]   and (t - hist_ext[side][0][0])   > max(args.win_stats, args.win_rest):
                hist_ext[side].popleft()
            while hist_speed[side] and (t - hist_speed[side][0][0]) > max(args.win_stats, args.win_rest):
                hist_speed[side].popleft()
            while hist_rest[side]  and (t - hist_rest[side][0][0])  > args.win_rest:
                hist_rest[side].popleft()

            ext_vals = [v for tt,v in hist_ext[side] if (t-tt) <= args.win_stats] or [m.wrist_ext_deg]
            spd_vals = [v for tt,v in hist_speed[side] if (t-tt) <= args.win_stats] or [m.speed_px]

            ext_mean_1s   = sum(ext_vals)/len(ext_vals)
            speed_mean_1s = sum(spd_vals)/len(spd_vals)

            rest_ratio = 0.0
            if len(hist_rest[side]) >= 2:
                rest_time = 0.0
                pt, pr = hist_rest[side][0]
                for tt, rr in list(hist_rest[side])[1:]:
                    dt = tt - pt
                    if pr:
                        rest_time += dt
                    pt, pr = tt, rr
                span = hist_rest[side][-1][0] - hist_rest[side][0][0]
                if span > 0:
                    rest_ratio = rest_time/span

            feats = [
                m.wrist_ext_deg, m.ulnar_dev_deg, m.finger_spread, m.speed_px,
                ext_mean_1s, speed_mean_1s, rest_ratio
            ]

            pred = clf.predict([feats])[0]
            p_risk = float(clf.predict_proba([feats])[0,1]) if hasattr(clf,"predict_proba") else 0.0

            status = f"Left: {'RISCO' if pred==1 else 'OK'} (p={p_risk:.2f})"
            color  = (0,0,255) if pred==1 else (0,160,0)

            put_text(frame, status, (10,y0), bg=color)
            y0 += 28

            put_text(frame,
                     f"Ext:{m.wrist_ext_deg:.0f}°  Ulnar:{m.ulnar_dev_deg:.0f}°  "
                     f"Vel:{m.speed_px:.0f}px/s  Rep:{rest_ratio:.2f}",
                     (10,y0))
            y0 += 28

        else:
            put_text(frame, "Sem mao esquerda detetada", (10,30), color=(0,0,255))

        cv2.imshow("SMART-GOV.HCA - Mao Esquerda", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
