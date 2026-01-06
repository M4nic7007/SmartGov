# src/collect_data.py
import time
import math
import cv2
import numpy as np
from pathlib import Path
from collections import deque, defaultdict
from joblib import load

from src.config import (
    CAMERA_FACE, CAMERA_POSTURE, CAMERA_HANDS,
    FRAME_WIDTH, FRAME_HEIGHT,
    EAR_THRESHOLD, WIN_PERCLOS, WIN_STATS,
    TH_SPEED_REST
)

from src.fatigue_module import FatigueAnalyzer
from src.pose_module import PoseAnalyzer
from src.posture.run_posture_model import posture_row_from_frame, MODEL as POSTURE_MODEL_PATH
from src.hand_module import HandAnalyzer

from src.telemetry.influx_writer import (
    InfluxWriter, load_influx_env,
    pick_fields, FACE_FIELDS, HAND_FIELDS, POSTURE_FIELDS
)

# -------- modelos --------
ROOT = Path(__file__).resolve().parents[1]  # .../SmartGov
FACE_MODEL_PATH = ROOT / "outputs" / "facial_model.pkl"
HAND_LEFT_MODEL_PATH = ROOT / "outputs" / "hand_left_model.pkl"
HAND_RIGHT_MODEL_PATH = ROOT / "outputs" / "hand_right_model.pkl"

# -------- timing --------
HZ = 5.0
DT = 1.0 / HZ
WIN_HAND_STATS = 1.0
WIN_HAND_REST = 10.0


# ============================================================
# Utils
# ============================================================
def safe_float(x, default=0.0) -> float:
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return float(default)
        return v
    except Exception:
        return float(default)


def normalize_label(pred) -> int:
    # 1=OK | 2=MAU
    p = int(pred)
    if p in (0, 1):
        return 1 if p == 0 else 2
    if p in (1, 2):
        return p
    return 2


def unwrap_model(obj, name: str):
    """
    Aceita:
    - estimator sklearn direto
    - dict embalado: {"model": estimator, ...} ou {"clf": estimator, ...}
    """
    if obj is None:
        return None
    if isinstance(obj, dict):
        if "model" in obj:
            return obj["model"]
        if "clf" in obj:
            return obj["clf"]
        raise RuntimeError(f"[ERRO] {name} é dict mas não tem 'model' nem 'clf'. keys={list(obj.keys())}")
    return obj


def proba_bad(clf, feats, bad_label_schema: int = 2):
    """
    Probabilidade da classe "má" no teu esquema (label=2).
    Aceita feats:
      - lista 1D: [f1, f2, ...]
      - lista 2D: [[f1, f2, ...]]
    """
    if clf is None or not hasattr(clf, "predict_proba"):
        return None

    X = feats
    if isinstance(feats, (list, tuple)) and (len(feats) > 0) and not isinstance(feats[0], (list, tuple, np.ndarray)):
        X = [feats]  # 1D -> 2D

    probs = clf.predict_proba(X)[0]
    classes = list(getattr(clf, "classes_", []))

    if not classes:
        return float(probs[-1])

    if bad_label_schema in classes:
        return float(probs[classes.index(bad_label_schema)])

    # se o modelo foi treinado 0/1, "mau" normalmente é 1
    if 1 in classes:
        return float(probs[classes.index(1)])

    return float(probs[-1])


def open_cam(idx: int, width: int, height: int, label: str):
    cap = cv2.VideoCapture(idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir a câmara {idx} ({label}).")

    print(f"[OK] Câmara {idx} aberta ({label})")
    return cap


def put_text(img, txt, org, scale=0.6, color=(255, 255, 255), bg=None):
    # protege contra img=None ou tipos errados
    if img is None or not isinstance(img, np.ndarray):
        return

    (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    if bg is not None:
        cv2.rectangle(img, (x - 4, y - h - 6), (x + w + 4, y + 4), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def resize_into_tile(frame, tile_w, tile_h, bg_color=(60, 60, 60)):
    tile = np.full((tile_h, tile_w, 3), bg_color, dtype=np.uint8)
    if frame is None or not isinstance(frame, np.ndarray):
        return tile
    h, w = frame.shape[:2]
    if h == 0 or w == 0:
        return tile
    scale = min(tile_w / w, tile_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    resized = cv2.resize(frame, (new_w, new_h))
    x0 = (tile_w - new_w) // 2
    y0 = (tile_h - new_h) // 2
    tile[y0:y0 + new_h, x0:x0 + new_w] = resized
    return tile


# ============================================================
# Fatigue state (LOCAL) + fatigue_row
# ============================================================
class FatigueState:
    """
    Mantém históricos para:
    - média/std do EAR nos últimos WIN_STATS segundos
    - PERCLOS nos últimos WIN_PERCLOS segundos
    """
    def __init__(self, win_1s: float, win_3s: float):
        self.win_1s = float(win_1s)
        self.win_3s = float(win_3s)
        self.hist_ear = deque()      # (t, ear_mean)
        self.hist_closed = deque()   # (t, closed_bool)

    def update(self, t: float, ear_left: float, ear_right: float, eye_closed: bool):
        ear_mean = 0.5 * (float(ear_left) + float(ear_right))
        self.hist_ear.append((t, ear_mean))
        self.hist_closed.append((t, bool(eye_closed)))

        while self.hist_ear and (t - self.hist_ear[0][0]) > self.win_3s:
            self.hist_ear.popleft()
        while self.hist_closed and (t - self.hist_closed[0][0]) > self.win_3s:
            self.hist_closed.popleft()

    def stats_1s(self):
        if not self.hist_ear:
            return 0.0, 0.0
        t_now = self.hist_ear[-1][0]
        vals = [v for tt, v in self.hist_ear if (t_now - tt) <= self.win_1s]
        if len(vals) < 2:
            return float(vals[-1]), 0.0
        mean = sum(vals) / len(vals)
        var = sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)
        return float(mean), float(var ** 0.5)

    def perclos_3s(self):
        hist = self.hist_closed
        if len(hist) < 2:
            return 0.0

        closed_time = 0.0
        pt, pc = hist[0]
        for tt, cc in list(hist)[1:]:
            dt = tt - pt
            if pc:
                closed_time += dt
            pt, pc = tt, cc

        span = hist[-1][0] - hist[0][0]
        if span <= 0:
            return 0.0
        return float(closed_time / span)


def fatigue_row(ts: int, m, state: FatigueState) -> dict:
    """
    m = FatigueMetrics (do fatigue_module)
    """
    if m is None or getattr(m, "eye_closed", None) is None:
        return {
            "ts": int(ts),
            "ear_left": 0.0,
            "ear_right": 0.0,
            "ear_mean": 0.0,
            "ear_mean_1s": 0.0,
            "ear_std_1s": 0.0,
            "perclos_3s": 0.0,
            "label": 1,
        }

    now = time.time()
    state.update(now, m.ear_left, m.ear_right, m.eye_closed)

    ear_mean = 0.5 * (float(m.ear_left) + float(m.ear_right))
    mean_1s, std_1s = state.stats_1s()
    perclos = state.perclos_3s()

    return {
        "ts": int(ts),
        "ear_left": float(m.ear_left),
        "ear_right": float(m.ear_right),
        "ear_mean": float(ear_mean),
        "ear_mean_1s": float(mean_1s),
        "ear_std_1s": float(std_1s),
        "perclos_3s": float(perclos),
        "label": 1,
    }


# ============================================================
# Hands state
# ============================================================
class HandsState:
    def __init__(self, win_stats=1.0, win_rest=10.0, th_speed_rest=15.0):
        self.win_stats = float(win_stats)
        self.win_rest = float(win_rest)
        self.th_speed_rest = float(th_speed_rest)
        self.hist_ext = defaultdict(deque)
        self.hist_spd = defaultdict(deque)
        self.hist_rst = defaultdict(deque)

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


# ============================================================
# MAIN
# ============================================================
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="S01")
    ap.add_argument("--camera_face_tag", default="frontal")
    ap.add_argument("--camera_posture_tag", default="lateral")
    ap.add_argument("--camera_hands_tag", default="top")
    # opcional: exigir as 2 mãos para escrever
    ap.add_argument("--require_both_hands", action="store_true")
    args = ap.parse_args()

    # Influx
    env = load_influx_env()
    writer = InfluxWriter(env, measurement="telemetry", batch_size=200, flush_interval_ms=1000)

    # Modelos (unwrap!)
    clf_face = unwrap_model(load(FACE_MODEL_PATH), "facial_model")
    clf_posture = unwrap_model(load(POSTURE_MODEL_PATH), "posture_model")
    clf_hl = unwrap_model(load(HAND_LEFT_MODEL_PATH), "hand_left_model")
    clf_hr = unwrap_model(load(HAND_RIGHT_MODEL_PATH), "hand_right_model")

    print("[INFO] Modelos carregados:",
          type(clf_face).__name__,
          type(clf_posture).__name__,
          type(clf_hl).__name__,
          type(clf_hr).__name__)

    # Analisadores
    fatigue = FatigueAnalyzer(ear_thresh=EAR_THRESHOLD)
    fatigue_state = FatigueState(win_1s=WIN_STATS, win_3s=WIN_PERCLOS)
    pose_posture = PoseAnalyzer()
    hand = HandAnalyzer(mirror=True, auto_swap=True)
    hands_state = HandsState(win_stats=WIN_HAND_STATS, win_rest=WIN_HAND_REST, th_speed_rest=TH_SPEED_REST)

    # Câmaras
    cap_face = open_cam(CAMERA_FACE, FRAME_WIDTH, FRAME_HEIGHT, "Face")
    cap_posture = cap_face if CAMERA_POSTURE == CAMERA_FACE else open_cam(CAMERA_POSTURE, FRAME_WIDTH, FRAME_HEIGHT, "Postura")
    cap_hands = open_cam(CAMERA_HANDS, FRAME_WIDTH, FRAME_HEIGHT, "Mãos")

    # UI
    CANVAS_W, CANVAS_H = 1280, 720
    TILE_W, TILE_H = 380, 240
    GAP = 30
    top = 90

    rec_on = True
    last_write_ts = None
    points_written = 0

    print("[INFO] Controlos: q=sair | p=pausar (REC OFF) | c=continuar (REC ON)")

    try:
        next_t = time.perf_counter()
        while True:
            ts = int(time.time())

            ok_f, frame_face = cap_face.read()
            ok_p, frame_posture = cap_posture.read()
            ok_h, frame_hands = cap_hands.read()

            # ============================================================
            # preparar outputs e flags (AND gate)
            # ============================================================
            row_face_out = None
            row_posture_out = None
            row_hand_left_out = None
            row_hand_right_out = None

            valid_face = False
            valid_posture = False
            valid_hands = False

            # ============================================================
            # FACE
            # ============================================================
            face_vis = frame_face.copy() if ok_f and isinstance(frame_face, np.ndarray) else None
            face_lm, m = None, None

            if ok_f and isinstance(frame_face, np.ndarray):
                face_lm, m = fatigue.process(frame_face)

                # gate anti-falsos positivos (MediaPipe às vezes “vê” cara no fundo)
                if face_lm is not None and m is not None and getattr(m, "eye_closed", None) is not None:
                    xs = [lm.x for lm in face_lm.landmark]
                    ys = [lm.y for lm in face_lm.landmark]
                    bw = (max(xs) - min(xs))
                    bh = (max(ys) - min(ys))
                    area = bw * bh

                    ear_mean = 0.5 * (float(m.ear_left) + float(m.ear_right))
                    bbox_ok = area > 0.02              # ajusta se precisares
                    ear_ok = 0.10 < ear_mean < 0.45    # EAR plausível

                    valid_face = bool(bbox_ok and ear_ok)

            if not valid_face:
                put_text(face_vis, "Sem face detetada", (10, 30), color=(255, 255, 255), bg=(0, 0, 255))
            else:
                row_face = fatigue_row(ts, m, fatigue_state)
                feats_face = [
                    safe_float(row_face.get("ear_left", 0.0)),
                    safe_float(row_face.get("ear_right", 0.0)),
                    safe_float(row_face.get("ear_mean", 0.0)),
                    safe_float(row_face.get("ear_mean_1s", 0.0)),
                    safe_float(row_face.get("ear_std_1s", 0.0)),
                    safe_float(row_face.get("perclos_3s", 0.0)),
                ]

                pred = clf_face.predict([feats_face])[0]
                label = normalize_label(pred)
                p_fatigue = proba_bad(clf_face, feats_face, bad_label_schema=2)

                row_face["label"] = int(label)
                if p_fatigue is not None:
                    row_face["p_fatigue"] = float(p_fatigue)

                row_face_out = row_face

                try:
                    face_vis = fatigue.draw(face_vis, face_lm)
                except Exception:
                    pass

                bg = (0, 0, 255) if label == 2 else (0, 180, 0)
                pp = float(p_fatigue) if p_fatigue is not None else 0.0
                put_text(face_vis, f"Face label={label} p={pp:.2f}", (10, 30), bg=bg)

            # ============================================================
            # POSTURE
            # ============================================================
            post_vis = frame_posture.copy() if ok_p and isinstance(frame_posture, np.ndarray) else None

            if ok_p and isinstance(frame_posture, np.ndarray):
                row_posture, vis_post = posture_row_from_frame(frame_posture, pose_posture, clf_posture, ts)

                if isinstance(vis_post, np.ndarray):
                    post_vis = vis_post
                else:
                    post_vis = frame_posture.copy()

                if row_posture is not None:
                    valid_posture = True

                    row_posture["label"] = normalize_label(row_posture.get("label", 1))
                    feats_p = [
                        safe_float(row_posture.get("trunk_deg", 0.0)),
                        safe_float(row_posture.get("shoulder_deg", 0.0)),
                        safe_float(row_posture.get("head_deg", 0.0)),
                    ]

                    if "p_bad_posture" not in row_posture or row_posture["p_bad_posture"] is None:
                        p_bad = proba_bad(clf_posture, feats_p, bad_label_schema=2)
                        if p_bad is not None:
                            row_posture["p_bad_posture"] = float(p_bad)

                    row_posture_out = row_posture

                    lbl = int(row_posture.get("label", 1))
                    p_bad = float(row_posture.get("p_bad_posture", 0.0) or 0.0)
                    bg = (0, 0, 255) if lbl == 2 else (0, 180, 0)
                    put_text(post_vis, f"Postura label={lbl} p={p_bad:.2f}", (10, 30), bg=bg)

            if not valid_posture:
                put_text(post_vis, "Sem postura detetada", (10, 30), color=(255, 255, 255), bg=(0, 0, 255))

            # ============================================================
            # HANDS
            # ============================================================
            hands_vis = frame_hands.copy() if ok_h and isinstance(frame_hands, np.ndarray) else None
            obs_list = []
            by_side = {}

            if ok_h and isinstance(frame_hands, np.ndarray):
                obs_list = hand.process(frame_hands) or []

                try:
                    hands_vis = hand.draw(hands_vis, obs_list)
                except Exception:
                    pass

                for o in obs_list:
                    if o.handedness not in by_side:
                        by_side[o.handedness] = o

                def build_hand_row(side, obs):
                    mm = obs.metrics
                    wrist_ext = safe_float(getattr(mm, "wrist_ext", 0.0))
                    ulnar_dev = safe_float(getattr(mm, "ulnar_dev", 0.0))
                    finger_spread = safe_float(getattr(mm, "finger_spread", 0.0))
                    speed = safe_float(getattr(mm, "speed", 0.0))

                    t = time.time()
                    hands_state.update(side, t, wrist_ext, speed)
                    ext_mean_1s, speed_mean_1s = hands_state.mean_1s(side)
                    rest_ratio = hands_state.rest_ratio(side)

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

                y = 30

                # Left
                if "Left" in by_side:
                    rowL = build_hand_row("Left", by_side["Left"])
                    featsL = [
                        rowL["wrist_ext"], rowL["ulnar_dev"], rowL["finger_spread"], rowL["speed"],
                        rowL["ext_mean_1s"], rowL["speed_mean_1s"], rowL["rest_ratio"]
                    ]
                    predL = clf_hl.predict([featsL])[0]
                    labelL = normalize_label(predL)
                    pL = proba_bad(clf_hl, featsL, bad_label_schema=2)

                    rowL["label"] = int(labelL)
                    if pL is not None:
                        rowL["p_risk"] = float(pL)
                    row_hand_left_out = rowL

                    bg = (0, 0, 255) if labelL == 2 else (0, 180, 0)
                    put_text(hands_vis, f"Left label={labelL} p={float(pL or 0.0):.2f}", (10, y), bg=bg)
                    y += 35

                # Right
                if "Right" in by_side:
                    rowR = build_hand_row("Right", by_side["Right"])
                    featsR = [
                        rowR["wrist_ext"], rowR["ulnar_dev"], rowR["finger_spread"], rowR["speed"],
                        rowR["ext_mean_1s"], rowR["speed_mean_1s"], rowR["rest_ratio"]
                    ]
                    predR = clf_hr.predict([featsR])[0]
                    labelR = normalize_label(predR)
                    pR = proba_bad(clf_hr, featsR, bad_label_schema=2)

                    rowR["label"] = int(labelR)
                    if pR is not None:
                        rowR["p_risk"] = float(pR)
                    row_hand_right_out = rowR

                    bg = (0, 0, 255) if labelR == 2 else (0, 180, 0)
                    put_text(hands_vis, f"Right label={labelR} p={float(pR or 0.0):.2f}", (10, y), bg=bg)
                    y += 35

                # gate mãos (1 mão ou 2 mãos)
                if args.require_both_hands:
                    valid_hands = ("Left" in by_side) and ("Right" in by_side)
                else:
                    valid_hands = bool(obs_list)

            if not valid_hands:
                put_text(hands_vis, "Sem mãos detetadas", (10, 30), color=(255, 255, 255), bg=(0, 0, 255))

            # ============================================================
            # AND GATE: só escreve se as 3 forem válidas
            # ============================================================
            all_ok = bool(valid_face and valid_posture and valid_hands)

            if rec_on and all_ok:
                # face
                writer.write_point(
                    module="face",
                    subject=args.subject,
                    camera=args.camera_face_tag,
                    model="face_model",
                    fields=pick_fields(row_face_out, FACE_FIELDS),
                    ts=ts
                )

                # posture
                writer.write_point(
                    module="posture",
                    subject=args.subject,
                    camera=args.camera_posture_tag,
                    model="posture_model",
                    fields=pick_fields(row_posture_out, POSTURE_FIELDS),
                    ts=ts
                )

                # hands
                if row_hand_left_out is not None:
                    writer.write_point(
                        module="hand_left",
                        subject=args.subject,
                        camera=args.camera_hands_tag,
                        model="hand_model",
                        fields=pick_fields(row_hand_left_out, HAND_FIELDS),
                        ts=ts
                    )
                if row_hand_right_out is not None:
                    writer.write_point(
                        module="hand_right",
                        subject=args.subject,
                        camera=args.camera_hands_tag,
                        model="hand_model",
                        fields=pick_fields(row_hand_right_out, HAND_FIELDS),
                        ts=ts
                    )

                points_written += 1
                last_write_ts = time.time()

            # ============================================================
            # CANVAS
            # ============================================================
            canvas = np.full((CANVAS_H, CANVAS_W, 3), (220, 220, 220), dtype=np.uint8)

            x0 = GAP
            x1 = x0 + TILE_W + GAP
            x2 = x1 + TILE_W + GAP

            canvas[top:top + TILE_H, x0:x0 + TILE_W] = resize_into_tile(post_vis, TILE_W, TILE_H)
            canvas[top:top + TILE_H, x1:x1 + TILE_W] = resize_into_tile(face_vis, TILE_W, TILE_H)
            canvas[top:top + TILE_H, x2:x2 + TILE_W] = resize_into_tile(hands_vis, TILE_W, TILE_H)

            put_text(canvas, "POSTURA", (x0, top - 15), color=(0, 0, 0))
            put_text(canvas, "FACE", (x1, top - 15), color=(0, 0, 0))
            put_text(canvas, "MÃOS", (x2, top - 15), color=(0, 0, 0))

            now = time.time()
            age = None if last_write_ts is None else (now - last_write_ts)

            rec_txt = "REC ON" if rec_on else "REC OFF"
            rec_bg = (0, 180, 0) if rec_on else (0, 0, 255)
            put_text(canvas, f"{rec_txt} | frames válidos={points_written}", (GAP, 40), bg=rec_bg)

            if age is None:
                put_text(canvas, "última escrita: --", (GAP + 300, 40), color=(0, 0, 0))
            else:
                ok_age = age <= 3.0
                bg = (0, 180, 0) if ok_age else (0, 0, 255)
                put_text(canvas, f"última escrita: {age:.1f}s", (GAP + 300, 40), bg=bg)

            if all_ok:
                put_text(canvas, "SYNC OK", (GAP + 650, 40), bg=(0, 180, 0))
            else:
                missing = []
                if not valid_posture:
                    missing.append("postura")
                if not valid_face:
                    missing.append("face")
                if not valid_hands:
                    missing.append("mãos")
                put_text(canvas, "SYNC WAIT: " + ",".join(missing), (GAP + 650, 40), bg=(0, 0, 255))

            cv2.imshow("SMARTGOV - Recolha (q sair | p pausa | c continua)", canvas)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("p"):
                rec_on = False
                print("[INFO] Pausa: REC OFF")
            if key == ord("c"):
                rec_on = True
                print("[INFO] Continuar: REC ON")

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

        try:
            writer.close()
        except Exception:
            pass

        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    main()
