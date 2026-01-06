# src/run_realtime_influx.py

import time
import math
import cv2
from collections import deque, defaultdict
from pathlib import Path
from joblib import load

from src.config import (
    CAMERA_FACE, CAMERA_POSTURE, CAMERA_HANDS,
    FRAME_WIDTH, FRAME_HEIGHT,
    EAR_THRESHOLD, WIN_PERCLOS, WIN_STATS,
    TH_SPEED_REST
)

from src.fatigue_module import FatigueAnalyzer

from src.telemetry.influx_writer import (
    InfluxWriter, load_influx_env,
    pick_fields, FACE_FIELDS, HAND_FIELDS, POSTURE_FIELDS
)

from src.pose_module import PoseAnalyzer
from src.posture.run_posture_model import (
    posture_row_from_frame,
    MODEL as POSTURE_MODEL_PATH
)

from src.hand_module import HandAnalyzer


# ------------------ PATHS DOS MODELOS ------------------
# ESTE SCRIPT ESTÁ EM src/, por isso o root é parents[1]
ROOT = Path(__file__).resolve().parents[1]
FACE_MODEL_PATH = ROOT / "outputs" / "facial_model.pkl"
HAND_LEFT_MODEL_PATH = ROOT / "outputs" / "hand_left_model.pkl"
HAND_RIGHT_MODEL_PATH = ROOT / "outputs" / "hand_right_model.pkl"


# ------------------ TIMING ------------------
HZ = 5.0
DT = 1.0 / HZ

WIN_HAND_STATS = 1.0
WIN_HAND_REST = 10.0


# ------------------ UI ------------------
def put_text(img, txt, org, scale=0.6, color=(255, 255, 255), bg=(0, 0, 0)):
    (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 2, y - h - 6), (x + w + 2, y + 4), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


# ------------------ CAMERA ------------------
def open_cam(idx: int, width: int, height: int):
    cap = cv2.VideoCapture(idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir a câmara {idx}.")
    return cap


# ------------------ HELPERS (ROBUST) ------------------
def safe_float(x, default=0.0) -> float:
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return float(default)
        return v
    except Exception:
        return float(default)


def normalize_label(pred) -> int:
    """
    Normaliza output do modelo para o teu esquema:
    1 = bom/OK
    2 = mau/risco/fadiga/má postura

    Aceita modelos treinados com:
    - 0/1  -> 0=bom, 1=mau
    - 1/2  -> 1=bom, 2=mau
    """
    p = int(pred)
    if p in (0, 1):
        return 1 if p == 0 else 2
    if p in (1, 2):
        return p
    return 2


def proba_bad(clf, feats, bad_label_schema: int = 2):
    """
    Probabilidade da classe "má" no TEU esquema (label=2).
    - Se classes do modelo forem [0,1], "má" é 1.
    - Se classes do modelo forem [1,2], "má" é 2.
    """
    if not hasattr(clf, "predict_proba"):
        return None

    probs = clf.predict_proba([feats])[0]
    classes = list(getattr(clf, "classes_", []))

    if not classes:
        return float(probs[-1])

    if bad_label_schema in classes:
        return float(probs[classes.index(bad_label_schema)])

    # modelo 0/1 -> mau=1
    if 1 in classes:
        return float(probs[classes.index(1)])

    return float(probs[-1])


def load_model(path: Path, name: str):
    """
    Aceita:
      - modelo direto (sklearn estimator/pipeline)
      - dict {"model": <clf>, "features": [...]}
    Retorna: (clf, feats_expected_or_None)
    """
    if not path.exists():
        raise RuntimeError(f"{name} não encontrado em: {path}")

    obj = load(path)
    if isinstance(obj, dict) and "model" in obj:
        clf = obj["model"]
        feats = obj.get("features")
        return clf, feats
    return obj, None


def warn_feats(name: str, feats_expected, feats_used):
    if not feats_expected:
        return
    if list(feats_expected) != list(feats_used):
        print(f"[WARN] Features do modelo '{name}' NÃO batem com as do realtime.")
        print(f"  modelo:   {list(feats_expected)}")
        print(f"  realtime: {list(feats_used)}")


# ------------------ HANDS STATE ------------------
class HandsState:
    def __init__(self, win_stats=1.0, win_rest=10.0, th_speed_rest=15.0):
        self.win_stats = float(win_stats)
        self.win_rest = float(win_rest)
        self.th_speed_rest = float(th_speed_rest)

        self.hist_ext = defaultdict(deque)  # side -> deque[(t, wrist_ext)]
        self.hist_spd = defaultdict(deque)  # side -> deque[(t, speed)]
        self.hist_rst = defaultdict(deque)  # side -> deque[(t, is_rest)]

    def update(self, side: str, t: float, wrist_ext: float, speed: float):
        self.hist_ext[side].append((t, float(wrist_ext)))
        self.hist_spd[side].append((t, float(speed)))
        self.hist_rst[side].append((t, bool(speed < self.th_speed_rest)))

        keep = max(self.win_stats, self.win_rest)
        for dq in (self.hist_ext[side], self.hist_spd[side], self.hist_rst[side]):
            while dq and (t - dq[0][0]) > keep:
                dq.popleft()

        while self.hist_rst[side] and (t - self.hist_rst[side][0][0]) > self.win_rest:
            self.hist_rst[side].popleft()

    def mean_1s(self, side: str):
        t = self.hist_ext[side][-1][0] if self.hist_ext[side] else None
        if t is None:
            return 0.0, 0.0

        ext_vals = [v for tt, v in self.hist_ext[side] if (t - tt) <= self.win_stats]
        spd_vals = [v for tt, v in self.hist_spd[side] if (t - tt) <= self.win_stats]

        ext_mean = float(sum(ext_vals) / len(ext_vals)) if ext_vals else 0.0
        spd_mean = float(sum(spd_vals) / len(spd_vals)) if spd_vals else 0.0
        return ext_mean, spd_mean

    def rest_ratio(self, side: str):
        hist = self.hist_rst[side]
        if len(hist) < 2:
            return 0.0

        rest_time = 0.0
        pt, pr = hist[0]
        for tt, rr in list(hist)[1:]:
            dt = tt - pt
            if pr:
                rest_time += dt
            pt, pr = tt, rr

        span = hist[-1][0] - hist[0][0]
        if span <= 0:
            return 0.0
        return float(rest_time / span)


def hand_row(ts: int, side: str, obs, state: HandsState) -> dict:
    m = obs.metrics

    # compatível com nomes novos/velhos
    wrist_ext = safe_float(getattr(m, "wrist_ext_deg", getattr(m, "wrist_ext", 0.0)))
    ulnar_dev = safe_float(getattr(m, "ulnar_dev_deg", getattr(m, "ulnar_dev", 0.0)))
    finger_spread = safe_float(getattr(m, "finger_spread", 0.0))
    speed = safe_float(getattr(m, "speed_px", getattr(m, "speed", 0.0)))

    t = time.time()
    state.update(side, t, wrist_ext, speed)

    ext_mean_1s, speed_mean_1s = state.mean_1s(side)
    rest_ratio = state.rest_ratio(side)

    return {
        "ts": int(ts),
        "wrist_ext": wrist_ext,
        "ulnar_dev": ulnar_dev,
        "finger_spread": finger_spread,
        "speed": speed,
        "ext_mean_1s": safe_float(ext_mean_1s),
        "speed_mean_1s": safe_float(speed_mean_1s),
        "rest_ratio": safe_float(rest_ratio),
        "label": 1,
    }


# ============================================================
#                        MAIN
# ============================================================
def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gui", action="store_true", help="Corre sem janelas (headless).")
    ap.add_argument("--subject", type=str, default="S01")
    ap.add_argument("--camera_face_tag", type=str, default="frontal")
    ap.add_argument("--camera_posture_tag", type=str, default="lateral")
    ap.add_argument("--camera_hands_tag", type=str, default="top")
    args = ap.parse_args()

    # ---------- Influx ----------
    env = load_influx_env()
    writer = InfluxWriter(env, measurement="telemetry", batch_size=200, flush_interval_ms=1000)

    # ---------- MODELOS ----------
    clf_face, face_feats_expected = load_model(FACE_MODEL_PATH, "Modelo facial")
    clf_posture, posture_feats_expected = load_model(POSTURE_MODEL_PATH, "Modelo postura")
    clf_hl, hand_left_feats_expected = load_model(HAND_LEFT_MODEL_PATH, "Modelo mão esquerda")
    clf_hr, hand_right_feats_expected = load_model(HAND_RIGHT_MODEL_PATH, "Modelo mão direita")

    # ---------- FACE ----------
    fatigue = FatigueAnalyzer(ear_thresh=EAR_THRESHOLD)

    # estado para features realtime (como no dashboard)
    hist_ear = deque()        # (t, ear_mean)
    hist_closed = deque()     # (t, eye_closed)

    face_feats_used = ["ear_left", "ear_right", "ear_mean", "ear_mean_1s", "ear_std_1s", "perclos_3s"]
    warn_feats("face", face_feats_expected, face_feats_used)

    # ---------- POSTURE ----------
    pose_posture = PoseAnalyzer()
    posture_feats_used = ["trunk_deg", "shoulder_deg", "head_deg"]
    warn_feats("posture", posture_feats_expected, posture_feats_used)

    # ---------- HANDS ----------
    hand = HandAnalyzer(mirror=True, auto_swap=True)
    hands_state = HandsState(win_stats=WIN_HAND_STATS, win_rest=WIN_HAND_REST, th_speed_rest=TH_SPEED_REST)

    hand_feats_used = ["wrist_ext", "ulnar_dev", "finger_spread", "speed", "ext_mean_1s", "speed_mean_1s", "rest_ratio"]
    warn_feats("hand_left", hand_left_feats_expected, hand_feats_used)
    warn_feats("hand_right", hand_right_feats_expected, hand_feats_used)

    # ---------- TAGS ----------
    subject = args.subject
    model_face = "face_model"
    model_posture = "posture_model"
    model_hand = "hand_model"

    # ---------- CAMERAS ----------
    cap_face = open_cam(CAMERA_FACE, FRAME_WIDTH, FRAME_HEIGHT)
    cap_posture = cap_face if CAMERA_POSTURE == CAMERA_FACE else open_cam(CAMERA_POSTURE, FRAME_WIDTH, FRAME_HEIGHT)
    cap_hands = open_cam(CAMERA_HANDS, FRAME_WIDTH, FRAME_HEIGHT)

    try:
        next_t = time.perf_counter()

        while True:
            ts = int(time.time())

            ok_f, frame_face = cap_face.read()
            ok_p, frame_posture = cap_posture.read()
            ok_h, frame_hands = cap_hands.read()

            # ---------- FACE ----------
            if ok_f and frame_face is not None:
                now = time.time()
                face_lm, m_f = fatigue.process(frame_face)

                if m_f is not None:
                    ear_left = safe_float(getattr(m_f, "ear_left", 0.0))
                    ear_right = safe_float(getattr(m_f, "ear_right", 0.0))
                    ear_mean = 0.5 * (ear_left + ear_right)
                    eye_closed = bool(getattr(m_f, "eye_closed", False))

                    hist_ear.append((now, ear_mean))
                    hist_closed.append((now, eye_closed))

                    while hist_ear and (now - hist_ear[0][0]) > WIN_PERCLOS:
                        hist_ear.popleft()
                    while hist_closed and (now - hist_closed[0][0]) > WIN_PERCLOS:
                        hist_closed.popleft()

                    vals_1s = [v for t, v in hist_ear if (now - t) <= WIN_STATS]
                    if len(vals_1s) >= 2:
                        mean_1s = sum(vals_1s) / len(vals_1s)
                        std_1s = (sum((x - mean_1s) ** 2 for x in vals_1s) / (len(vals_1s) - 1)) ** 0.5
                    else:
                        mean_1s, std_1s = ear_mean, 0.0

                    perclos = 0.0
                    if len(hist_closed) >= 2:
                        closed = 0.0
                        pt, pc = hist_closed[0]
                        for tt, cc in list(hist_closed)[1:]:
                            dt = tt - pt
                            if pc:
                                closed += dt
                            pt, pc = tt, cc
                        span = hist_closed[-1][0] - hist_closed[0][0]
                        if span > 0:
                            perclos = closed / span

                    row_face = {
                        "ts": int(ts),
                        "ear_left": ear_left,
                        "ear_right": ear_right,
                        "ear_mean": safe_float(ear_mean),
                        "ear_mean_1s": safe_float(mean_1s),
                        "ear_std_1s": safe_float(std_1s),
                        "perclos_3s": safe_float(perclos),
                        "label": 1,
                    }

                    feats_face = [
                        row_face["ear_left"], row_face["ear_right"], row_face["ear_mean"],
                        row_face["ear_mean_1s"], row_face["ear_std_1s"], row_face["perclos_3s"]
                    ]

                    pred_face_raw = clf_face.predict([feats_face])[0]
                    label_face = normalize_label(pred_face_raw)
                    p_fatigue = proba_bad(clf_face, feats_face, bad_label_schema=2)

                    row_face["label"] = int(label_face)
                    if p_fatigue is not None:
                        row_face["p_fatigue"] = float(p_fatigue)

                    writer.write_point(
                        module="face",
                        subject=subject,
                        camera=args.camera_face_tag,
                        model=model_face,
                        fields=pick_fields(row_face, FACE_FIELDS),
                        ts=ts,
                    )

                    if not args.no_gui:
                        vis = frame_face.copy()
                        try:
                            if face_lm is not None:
                                vis = fatigue.draw(vis, face_lm)
                        except Exception:
                            pass
                        txt = "FADIGA" if label_face == 2 else "OK"
                        bg = (0, 0, 255) if label_face == 2 else (0, 160, 0)
                        pp = float(p_fatigue or 0.0)
                        put_text(vis, f"Face: {txt} (p={pp:.2f})", (10, 30), bg=bg)
                        cv2.imshow("Realtime - Face", vis)

            # ---------- POSTURE ----------
            if ok_p and frame_posture is not None:
                row_posture, vis_post = posture_row_from_frame(frame_posture, pose_posture, clf_posture, ts)
                if row_posture is not None:
                    row_posture["label"] = normalize_label(row_posture.get("label", 1))

                    if "p_bad_posture" not in row_posture or row_posture["p_bad_posture"] is None:
                        feats_p = [
                            safe_float(row_posture.get("trunk_deg", 0.0)),
                            safe_float(row_posture.get("shoulder_deg", 0.0)),
                            safe_float(row_posture.get("head_deg", 0.0)),
                        ]
                        p_bad = proba_bad(clf_posture, feats_p, bad_label_schema=2)
                        if p_bad is not None:
                            row_posture["p_bad_posture"] = float(p_bad)

                    writer.write_point(
                        module="posture",
                        subject=subject,
                        camera=args.camera_posture_tag,
                        model=model_posture,
                        fields=pick_fields(row_posture, POSTURE_FIELDS),
                        ts=ts,
                    )

                    if not args.no_gui and vis_post is not None:
                        lbl = int(row_posture.get("label", 1))
                        p_bad = float(row_posture.get("p_bad_posture", 0.0) or 0.0)
                        txt = "MÁ" if lbl == 2 else "BOA"
                        bg = (0, 0, 255) if lbl == 2 else (0, 160, 0)
                        put_text(vis_post, f"Postura: {txt} (p={p_bad:.2f})", (10, 30), bg=bg)
                        cv2.imshow("Realtime - Posture", vis_post)

            # ---------- HANDS ----------
            if ok_h and frame_hands is not None:
                obs_list = hand.process(frame_hands)

                by_side = {}
                for o in obs_list:
                    if o.handedness not in by_side:
                        by_side[o.handedness] = o

                vis_h = None
                if not args.no_gui:
                    vis_h = frame_hands.copy()
                    try:
                        vis_h = hand.draw(vis_h, obs_list)
                    except Exception:
                        pass

                # LEFT
                if "Left" in by_side:
                    row_hl = hand_row(ts, "Left", by_side["Left"], hands_state)
                    feats_hl = [
                        row_hl["wrist_ext"], row_hl["ulnar_dev"], row_hl["finger_spread"], row_hl["speed"],
                        row_hl["ext_mean_1s"], row_hl["speed_mean_1s"], row_hl["rest_ratio"]
                    ]

                    pred_raw = clf_hl.predict([feats_hl])[0]
                    label_hl = normalize_label(pred_raw)
                    p_risk = proba_bad(clf_hl, feats_hl, bad_label_schema=2)

                    row_hl["label"] = int(label_hl)
                    if p_risk is not None:
                        row_hl["p_risk"] = float(p_risk)

                    writer.write_point(
                        module="hand_left",
                        subject=subject,
                        camera=args.camera_hands_tag,
                        model=model_hand,
                        fields=pick_fields(row_hl, HAND_FIELDS),
                        ts=ts,
                    )

                    if not args.no_gui and vis_h is not None:
                        txt = "RISCO" if label_hl == 2 else "OK"
                        bg = (0, 0, 255) if label_hl == 2 else (0, 160, 0)
                        pp = float(p_risk or 0.0)
                        put_text(vis_h, f"Left: {txt} (p={pp:.2f})", (10, 30), bg=bg)

                # RIGHT
                if "Right" in by_side:
                    row_hr = hand_row(ts, "Right", by_side["Right"], hands_state)
                    feats_hr = [
                        row_hr["wrist_ext"], row_hr["ulnar_dev"], row_hr["finger_spread"], row_hr["speed"],
                        row_hr["ext_mean_1s"], row_hr["speed_mean_1s"], row_hr["rest_ratio"]
                    ]

                    pred_raw = clf_hr.predict([feats_hr])[0]
                    label_hr = normalize_label(pred_raw)
                    p_risk = proba_bad(clf_hr, feats_hr, bad_label_schema=2)

                    row_hr["label"] = int(label_hr)
                    if p_risk is not None:
                        row_hr["p_risk"] = float(p_risk)

                    writer.write_point(
                        module="hand_right",
                        subject=subject,
                        camera=args.camera_hands_tag,
                        model=model_hand,
                        fields=pick_fields(row_hr, HAND_FIELDS),
                        ts=ts,
                    )

                    if not args.no_gui and vis_h is not None:
                        txt = "RISCO" if label_hr == 2 else "OK"
                        bg = (0, 0, 255) if label_hr == 2 else (0, 160, 0)
                        pp = float(p_risk or 0.0)
                        put_text(vis_h, f"Right: {txt} (p={pp:.2f})", (10, 60), bg=bg)

                if not args.no_gui and vis_h is not None:
                    cv2.imshow("Realtime - Hands", vis_h)

            # ---------- QUIT ----------
            if not args.no_gui:
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

            # ---------- CLOCK ----------
            next_t += DT
            sleep_s = next_t - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)
            else:
                next_t = time.perf_counter()

    finally:
        try:
            cap_face.release()
        except Exception:
            pass
        if cap_posture is not cap_face:
            try:
                cap_posture.release()
            except Exception:
                pass
        try:
            cap_hands.release()
        except Exception:
            pass

        writer.close()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    main()
