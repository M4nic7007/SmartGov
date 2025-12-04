# src/main.py
import cv2
import time
import argparse
from collections import deque, defaultdict
from pathlib import Path
from joblib import load

from src.config import (
    CAMERA_FACE, CAMERA_HANDS, CAMERA_POSTURE,
    FRAME_WIDTH, FRAME_HEIGHT,
    EAR_THRESHOLD, WIN_PERCLOS, WIN_STATS,
    TH_SPEED_REST,          # <--- NOVO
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


def put_text(img, txt, org, scale=0.6, color=(255, 255, 255), bg=(0, 0, 0)):
    (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 2, y - h - 6), (x + w + 2, y + 4), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def open_cam(idx: int, width: int, height: int, label: str):
    """Abre câmara de forma segura. Retorna None se falhar."""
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


def main():
    # ---------------------------
    #  Carregar modelos
    # ---------------------------
    clf_posture = load(POSTURE_MODEL) if POSTURE_MODEL.exists() else None
    clf_face    = load(FACIAL_MODEL)  if FACIAL_MODEL.exists()  else None
    clf_hand = {
        "Right": load(RIGHT_MODEL) if RIGHT_MODEL.exists() else None,
        "Left":  load(LEFT_MODEL)  if LEFT_MODEL.exists()  else None,
    }

    pose = PoseAnalyzer()
    fat  = FatigueAnalyzer(ear_thresh=EAR_THRESHOLD)
    hand = HandAnalyzer(mirror=True, auto_swap=True)

    # ---------------------------
    #  Histórico face (EAR/PERCLOS)
    # ---------------------------
    hist_ear    = deque()
    hist_closed = deque()

    # ---------------------------
    #  Histórico mãos
    # ---------------------------
    hist_ext   = defaultdict(deque)
    hist_speed = defaultdict(deque)
    hist_rest  = defaultdict(deque)

    # ---------------------------
    #  Abrir câmaras via config
    # ---------------------------
    cap_posture = open_cam(CAMERA_POSTURE, FRAME_WIDTH, FRAME_HEIGHT, "Postura")
    cap_face    = open_cam(CAMERA_FACE,    FRAME_WIDTH, FRAME_HEIGHT, "Face/Fadiga")
    cap_hands   = open_cam(CAMERA_HANDS,   FRAME_WIDTH, FRAME_HEIGHT, "Mãos")

    if not any([cap_posture, cap_face, cap_hands]):
        print("[ERRO] Nenhuma câmara disponível. A sair.")
        return

    print(f"[INFO] Dashboard iniciado: posture={CAMERA_POSTURE}, face={CAMERA_FACE}, hands={CAMERA_HANDS}")

    # ---------------------------
    #  LOOP PRINCIPAL
    # ---------------------------
    while True:
        now = time.time()

        # ---------------------------
        #  POSTURA
        # ---------------------------
        if cap_posture is not None:
            ok_p, frame_p = cap_posture.read()
            if ok_p:
                out = pose.process(frame_p)
                frame_p = pose.draw(frame_p, out["landmarks"])

                m = out["metrics"]
                if m.valid:
                    feats = [[m.trunk_inclination_deg,
                              m.shoulder_alignment_deg,
                              m.head_tilt_deg]]

                    if clf_posture:
                        pred = clf_posture.predict(feats)[0]
                        p = float(clf_posture.predict_proba(feats)[0, 1]) if hasattr(clf_posture, "predict_proba") else 0.0
                        status = "POSTURA MA" if pred == 1 else "POSTURA OK"
                        color  = (0,0,255) if pred==1 else (0,200,0)
                    else:
                        status, p, color = "SEM MODELO", 0.0, (80,80,80)

                    put_text(frame_p, f"{status} (p={p:.2f})", (10, 30), bg=color)
                else:
                    put_text(frame_p, "Sem landmarks de postura", (10,30), color=(0,0,255))

                cv2.imshow("SMART-GOV.HCA - Postura", frame_p)

        # ---------------------------
        #  FACE / FADIGA
        # ---------------------------
        if cap_face is not None:
            ok_f, frame_f = cap_face.read()
            if ok_f:
                face_lm, m_f = fat.process(frame_f)
                frame_f = fat.draw(frame_f, face_lm)

                if m_f:
                    ear_mean = 0.5 * (m_f.ear_left + m_f.ear_right)
                    hist_ear.append((now, ear_mean))
                    hist_closed.append((now, m_f.eye_closed))

                    # janelas
                    while hist_ear and (now - hist_ear[0][0]) > WIN_PERCLOS:
                        hist_ear.popleft()
                    while hist_closed and (now - hist_closed[0][0]) > WIN_PERCLOS:
                        hist_closed.popleft()

                    # EAR 1s
                    vals_1s = [v for t,v in hist_ear if (now - t) <= WIN_STATS]
                    if len(vals_1s) >= 2:
                        mean_1s = sum(vals_1s)/len(vals_1s)
                        std_1s = (sum((x-mean_1s)**2 for x in vals_1s)/(len(vals_1s)-1))**0.5
                    else:
                        mean_1s, std_1s = ear_mean, 0.0

                    # PERCLOS
                    perclos = 0.0
                    if len(hist_closed) >= 2:
                        closed = 0.0
                        pt, pc = hist_closed[0]
                        for tt, cc in list(hist_closed)[1:]:
                            dt = tt - pt
                            if pc: closed += dt
                            pt, pc = tt, cc
                        span = hist_closed[-1][0] - hist_closed[0][0]
                        if span > 0:
                            perclos = closed / span

                    put_text(frame_f, f"EAR L/R: {m_f.ear_left:.2f}/{m_f.ear_right:.2f}", (10,20))
                    put_text(frame_f, f"mean1s:{mean_1s:.2f} std1s:{std_1s:.2f}", (10,45))
                    put_text(frame_f, f"PERCLOS:{perclos:.2f}", (10,70))

                    if clf_face:
                        feats = [[m_f.ear_left, m_f.ear_right,
                                  ear_mean, mean_1s, std_1s, perclos]]
                        pred = clf_face.predict(feats)[0]
                        p = float(clf_face.predict_proba(feats)[0,1]) if hasattr(clf_face, "predict_proba") else 0.0
                        status = "FADIGA" if pred==1 else "OK"
                        color  = (0,0,255) if pred==1 else (0,200,0)
                        put_text(frame_f, f"Face: {status} (p={p:.2f})", (10,95), bg=color)
                    else:
                        put_text(frame_f, "SEM MODELO FACE", (10,95), bg=(80,80,80))
                else:
                    put_text(frame_f, "Sem face detetada", (10,20), color=(0,0,255))

                cv2.imshow("SMART-GOV.HCA - Fadiga", frame_f)

        # ---------------------------
        #  MÃOS — ESQ + DIR
        # ---------------------------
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

                        hist_ext[side].append((now, m_h.wrist_ext_deg))
                        hist_speed[side].append((now, m_h.speed_px))
                        hist_rest[side].append((now, m_h.speed_px < TH_SPEED_REST))

                        # limpar histórico > 1s
                        for dq in (hist_ext[side], hist_speed[side], hist_rest[side]):
                            while dq and (now - dq[0][0]) > 1.0:
                                dq.popleft()

                        ext_vals = [v for _,v in hist_ext[side]]
                        spd_vals = [v for _,v in hist_speed[side]]
                        ext_mean = sum(ext_vals)/len(ext_vals) if ext_vals else m_h.wrist_ext_deg
                        spd_mean = sum(spd_vals)/len(spd_vals) if spd_vals else m_h.speed_px

                        rest_ratio = sum(1 for _,r in hist_rest[side] if r) / max(1,len(hist_rest[side]))

                        clf_side = clf_hand.get(side)
                        if clf_side:
                            feats = [[m_h.wrist_ext_deg,
                                      m_h.ulnar_dev_deg,
                                      m_h.finger_spread,
                                      m_h.speed_px,
                                      ext_mean,
                                      spd_mean,
                                      rest_ratio]]
                            pred = clf_side.predict(feats)[0]
                            p = float(clf_side.predict_proba(feats)[0,1]) if hasattr(clf_side,"predict_proba") else 0.0
                            status = f"{side}: RISCO" if pred==1 else f"{side}: OK"
                            color = (0,0,255) if pred==1 else (0,200,0)
                        else:
                            status, p, color = f"{side}: SEM MODELO", 0.0, (80,80,80)

                        put_text(frame_h, f"{status} (p={p:.2f})", (10,y0), bg=color)
                        y0 += 25
                        put_text(
                            frame_h,
                            f"Ext:{m_h.wrist_ext_deg:.0f}° Ulnar:{m_h.ulnar_dev_deg:.0f}° "
                            f"Vel:{m_h.speed_px:.0f}px/s Rep:{rest_ratio:.2f}",
                            (10,y0)
                        )
                        y0 += 25
                else:
                    put_text(frame_h, "Sem mãos detetadas", (10,20), color=(0,0,255))

                cv2.imshow("SMART-GOV.HCA - Mãos", frame_h)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # fechar
    if cap_posture: cap_posture.release()
    if cap_face: cap_face.release()
    if cap_hands: cap_hands.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
