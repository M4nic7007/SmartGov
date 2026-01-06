# src/dashboard.py
import cv2
import time
import numpy as np
from collections import deque, defaultdict
from pathlib import Path
from joblib import load

from src.config import (
    CAMERA_FACE, CAMERA_HANDS, CAMERA_POSTURE,
    FRAME_WIDTH, FRAME_HEIGHT,
    EAR_THRESHOLD, WIN_PERCLOS, WIN_STATS,
    TH_SPEED_REST,
)

from src.pose_module import PoseAnalyzer
from src.fatigue_module import FatigueAnalyzer
from src.hand_module import HandAnalyzer


ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "outputs"

POSTURE_MODEL = OUTDIR / "posture_model.pkl"
FACIAL_MODEL  = OUTDIR / "facial_model.pkl"
RIGHT_MODEL   = OUTDIR / "hand_right_model.pkl"
LEFT_MODEL    = OUTDIR / "hand_left_model.pkl"


# ------------------ helpers modelo ------------------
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


def normalize_label(pred) -> int:
    """
    Normaliza para o teu esquema:
    1 = OK/bom
    2 = MAU/risco/fadiga/má postura

    Aceita modelos:
    - 0/1 (0=OK, 1=MAU)
    - 1/2 (1=OK, 2=MAU)
    """
    p = int(pred)
    if p in (0, 1):
        return 1 if p == 0 else 2
    if p in (1, 2):
        return p
    return 2


def proba_bad(clf, feats, bad_label_schema: int = 2):
    """
    Probabilidade da classe "má" segundo o teu esquema (label=2).
    Se classes forem [0,1], "má" = 1.
    Se classes forem [1,2], "má" = 2.
    """
    if clf is None or not hasattr(clf, "predict_proba"):
        return None

    probs = clf.predict_proba(feats)[0]
    classes = list(getattr(clf, "classes_", []))

    if not classes:
        return float(probs[-1])

    if bad_label_schema in classes:
        return float(probs[classes.index(bad_label_schema)])

    if 1 in classes:
        return float(probs[classes.index(1)])

    return float(probs[-1])


# ------------------ UI ------------------
def put_text(img, txt, org, scale=0.6, color=(255, 255, 255), bg=None):
    (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    if bg is not None:
        cv2.rectangle(img, (x - 4, y - h - 6), (x + w + 4, y + 4), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 1, cv2.LINE_AA)


def open_cam(idx: int, width: int, height: int, label: str):
    if idx < 0:
        print(f"[INFO] {label}: desativada (idx={idx}).")
        return None

    cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        print(f"[WARN] {label}: não foi possível abrir câmara {idx}.")
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    print(f"[INFO] Câmara {idx} ({label}) aberta.")
    return cap


def resize_into_tile(frame, tile_w, tile_h, bg_color=(80, 80, 80)):
    tile = np.full((tile_h, tile_w, 3), bg_color, dtype=np.uint8)
    if frame is None:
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


def main():
    # ---------- carregar modelos ----------
    clf_posture = unwrap_model(load(POSTURE_MODEL), "posture_model") if POSTURE_MODEL.exists() else None
    clf_face    = unwrap_model(load(FACIAL_MODEL),  "facial_model")  if FACIAL_MODEL.exists()  else None

    clf_hand = {
        "Right": unwrap_model(load(RIGHT_MODEL), "hand_right_model") if RIGHT_MODEL.exists() else None,
        "Left":  unwrap_model(load(LEFT_MODEL),  "hand_left_model")  if LEFT_MODEL.exists()  else None,
    }

    pose = PoseAnalyzer()
    fat  = FatigueAnalyzer(ear_thresh=EAR_THRESHOLD)
    hand = HandAnalyzer(mirror=True, auto_swap=True)

    # ---------- históricos ----------
    hist_ear    = deque()
    hist_closed = deque()

    hist_ext   = defaultdict(deque)
    hist_speed = defaultdict(deque)
    hist_rest  = defaultdict(deque)

    # ---------- abrir câmaras ----------
    cap_posture = open_cam(CAMERA_POSTURE, FRAME_WIDTH, FRAME_HEIGHT, "Postura")
    cap_face    = open_cam(CAMERA_FACE,    FRAME_WIDTH, FRAME_HEIGHT, "Face/Fadiga")
    cap_hands   = open_cam(CAMERA_HANDS,   FRAME_WIDTH, FRAME_HEIGHT, "Mãos")

    if not any([cap_posture, cap_face, cap_hands]):
        print("[ERRO] Nenhuma câmara disponível. A sair.")
        return

    print(f"[INFO] Dashboard iniciado: posture={CAMERA_POSTURE}, face={CAMERA_FACE}, hands={CAMERA_HANDS}")

    # ---------- layout ----------
    CANVAS_W, CANVAS_H = 1280, 720
    TILE_W, TILE_H = 320, 200
    GAP_X = 60
    top_margin = 80

    total_tiles_w = 3 * TILE_W + 2 * GAP_X
    start_x = (CANVAS_W - total_tiles_w) // 2

    tile_positions = {
        "posture": (start_x + 0 * (TILE_W + GAP_X), top_margin),
        "face":    (start_x + 1 * (TILE_W + GAP_X), top_margin),
        "hands":   (start_x + 2 * (TILE_W + GAP_X), top_margin),
    }

    while True:
        now = time.time()
        canvas = np.full((CANVAS_H, CANVAS_W, 3), (220, 220, 220), dtype=np.uint8)

        scores = {"posture": None, "face": None, "hands": None}

        # ==================================================
        # POSTURA
        # ==================================================
        frame_posture_vis = None
        if cap_posture is not None:
            ok_p, frame_p = cap_posture.read()
            if ok_p:
                out = pose.process(frame_p)
                frame_p = pose.draw(frame_p, out["landmarks"])
                m = out["metrics"]

                if m.valid:
                    feats = [[float(m.trunk_inclination_deg),
                              float(m.shoulder_alignment_deg),
                              float(m.head_tilt_deg)]]

                    if clf_posture:
                        pred_raw = clf_posture.predict(feats)[0]
                        label = normalize_label(pred_raw)
                        p_bad = proba_bad(clf_posture, feats, bad_label_schema=2)
                        p = float(p_bad if p_bad is not None else (1.0 if label == 2 else 0.0))

                        scores["posture"] = p
                        status = "Má" if label == 2 else "Boa"
                        color  = (0, 0, 255) if label == 2 else (0, 180, 0)
                    else:
                        status, p, color = "Sem modelo", 0.0, (80, 80, 80)

                    put_text(frame_p, f"Postura: {status} (p={p:.2f})", (10, 30), bg=color)
                else:
                    put_text(frame_p, "Sem landmarks de postura", (10, 30), color=(0, 0, 255))

                frame_posture_vis = frame_p

        # ==================================================
        # FACE / FADIGA
        # ==================================================
        frame_face_vis = None
        if cap_face is not None:
            ok_f, frame_f = cap_face.read()
            if ok_f:
                face_lm, m_f = fat.process(frame_f)
                frame_f = fat.draw(frame_f, face_lm)

                if m_f:
                    ear_mean = 0.5 * (m_f.ear_left + m_f.ear_right)
                    hist_ear.append((now, ear_mean))
                    hist_closed.append((now, bool(m_f.eye_closed)))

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

                    if clf_face:
                        feats = [[float(m_f.ear_left), float(m_f.ear_right),
                                  float(ear_mean), float(mean_1s), float(std_1s), float(perclos)]]
                        pred_raw = clf_face.predict(feats)[0]
                        label = normalize_label(pred_raw)
                        p_bad = proba_bad(clf_face, feats, bad_label_schema=2)
                        p = float(p_bad if p_bad is not None else (1.0 if label == 2 else 0.0))

                        scores["face"] = p
                        status = "Fadiga" if label == 2 else "OK"
                        color  = (0, 0, 255) if label == 2 else (0, 180, 0)
                    else:
                        status, p, color = "Sem modelo", 0.0, (80, 80, 80)

                    put_text(frame_f, f"EAR L/R: {m_f.ear_left:.2f}/{m_f.ear_right:.2f}", (10, 20))
                    put_text(frame_f, f"mean1s:{mean_1s:.2f} std1s:{std_1s:.2f}", (10, 45))
                    put_text(frame_f, f"PERCLOS:{perclos:.2f}", (10, 70))
                    put_text(frame_f, f"Face: {status} (p={p:.2f})", (10, 95), bg=color)
                else:
                    put_text(frame_f, "Sem face detetada", (10, 20), color=(0, 0, 255))

                frame_face_vis = frame_f

        # ==================================================
        # MÃOS
        # ==================================================
        frame_hands_vis = None
        hands_score = None
        if cap_hands is not None:
            ok_h, frame_h = cap_hands.read()
            if ok_h:
                obs_list = hand.process(frame_h)
                frame_h = hand.draw(frame_h, obs_list)

                y0 = 20
                if obs_list:
                    for obs in obs_list:
                        side = obs.handedness
                        m_h = obs.metrics

                        hist_ext[side].append((now, float(m_h.wrist_ext)))
                        hist_speed[side].append((now, float(m_h.speed)))
                        hist_rest[side].append((now, float(m_h.speed) < TH_SPEED_REST))


                        while hist_ext[side] and (now - hist_ext[side][0][0]) > 1.0:
                            hist_ext[side].popleft()
                        while hist_speed[side] and (now - hist_speed[side][0][0]) > 1.0:
                            hist_speed[side].popleft()
                        while hist_rest[side] and (now - hist_rest[side][0][0]) > 1.0:
                            hist_rest[side].popleft()

                        ext_vals = [v for _, v in hist_ext[side]]
                        spd_vals = [v for _, v in hist_speed[side]]
                        ext_mean = (sum(ext_vals) / len(ext_vals)) if ext_vals else m_h.wrist_ext_deg
                        spd_mean = (sum(spd_vals) / len(spd_vals)) if spd_vals else m_h.speed_px
                        rest_ratio = (sum(1 for _, r in hist_rest[side] if r) / max(1, len(hist_rest[side])))

                        clf_side = clf_hand.get(side)
                        if clf_side:
                            feats = [[float(m_h.wrist_ext),
                                      float(m_h.ulnar_dev),
                                      float(m_h.finger_spread),
                                      float(m_h.speed),
                                      float(ext_mean),
                                      float(spd_mean),
                                      float(rest_ratio)]]


                            pred_raw = clf_side.predict(feats)[0]
                            label = normalize_label(pred_raw)
                            p_bad = proba_bad(clf_side, feats, bad_label_schema=2)
                            p = float(p_bad if p_bad is not None else (1.0 if label == 2 else 0.0))

                            hands_score = p if hands_score is None else max(hands_score, p)

                            status = "RISCO" if label == 2 else "OK"
                            color = (0, 0, 255) if label == 2 else (0, 200, 0)
                        else:
                            status, p, color = "SEM MODELO", 0.0, (80, 80, 80)

                        put_text(frame_h, f"{side}: {status} (p={p:.2f})", (10, y0), bg=color)
                        y0 += 25
                        put_text(frame_h,
                                f"Ext:{m_h.wrist_ext:.0f}° "
                                f"Ulnar:{m_h.ulnar_dev:.0f}° "
                                f"Vel:{m_h.speed:.0f}px/s "
                                f"Rep:{rest_ratio:.2f}",
                                (10, y0))
                        y0 += 25
                else:
                    put_text(frame_h, "Sem mãos detetadas", (10, 20), color=(0, 0, 255))

                frame_hands_vis = frame_h

        if hands_score is not None:
            scores["hands"] = hands_score

        # ==================================================
        # COMPOR TILES
        # ==================================================
        x, y = tile_positions["posture"]
        canvas[y:y + TILE_H, x:x + TILE_W] = resize_into_tile(frame_posture_vis, TILE_W, TILE_H)
        s_posture = scores["posture"]
        put_text(canvas, f"Postura score: {s_posture:.2f}" if s_posture is not None else "Postura score: --",
                 (x, y + TILE_H + 25), color=(0, 0, 0))

        x, y = tile_positions["face"]
        canvas[y:y + TILE_H, x:x + TILE_W] = resize_into_tile(frame_face_vis, TILE_W, TILE_H)
        s_face = scores["face"]
        put_text(canvas, f"Face score: {s_face:.2f}" if s_face is not None else "Face score: --",
                 (x, y + TILE_H + 25), color=(0, 0, 0))

        x, y = tile_positions["hands"]
        canvas[y:y + TILE_H, x:x + TILE_W] = resize_into_tile(frame_hands_vis, TILE_W, TILE_H)
        s_hands = scores["hands"]
        put_text(canvas, f"Mãos score: {s_hands:.2f}" if s_hands is not None else "Mãos score: --",
                 (x, y + TILE_H + 25), color=(0, 0, 0))

        # ==================================================
        # SCORE GERAL
        # ==================================================
        valid_scores = [v for v in scores.values() if v is not None]
        if valid_scores:
            general = sum(valid_scores) / len(valid_scores)
            status = "RISCO" if general >= 0.5 else "OK"
            color = (0, 0, 255) if general >= 0.5 else (0, 180, 0)
            txt = f"General score: {general:.2f} ({status})"
        else:
            color = (80, 80, 80)
            txt = "General score: --"

        put_text(canvas, txt, (CANVAS_W // 2 - 200, CANVAS_H - 80),
                 color=(255, 255, 255), bg=color)

        cv2.imshow("SMART-GOV.HCA - Dashboard", canvas)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    if cap_posture: cap_posture.release()
    if cap_face: cap_face.release()
    if cap_hands: cap_hands.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
