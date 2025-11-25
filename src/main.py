import cv2
import time
import argparse
from collections import deque, defaultdict
from pathlib import Path
from joblib import load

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
    """Abre câmara; se falhar devolve None mas não rebenta o programa."""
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
    ap = argparse.ArgumentParser()

    # ------- índices das câmaras -------
    ap.add_argument("--cam-posture", type=int, default=-2, help="Índice da câmara para postura")
    ap.add_argument("--cam-face", type=int, default=0, help="Índice da câmara para face/fadiga")
    ap.add_argument("--cam-hands", type=int, default=1, help="Índice da câmara para mãos (opcional; -1 desativa)")

    # resoluções
    ap.add_argument("--width-posture", type=int, default=1280)
    ap.add_argument("--height-posture", type=int, default=720)
    ap.add_argument("--width-face", type=int, default=1280)
    ap.add_argument("--height-face", type=int, default=720)
    ap.add_argument("--width-hands", type=int, default=1280)
    ap.add_argument("--height-hands", type=int, default=720)

    args = ap.parse_args()

    used = {}  # idx -> papel
    roles = [("postura", "cam_posture"), ("face", "cam_face"), ("mãos", "cam_hands")]
    for label, attr in roles:
        idx = getattr(args, attr)
        if idx < 0:
            continue
        if idx in used:
            print(f"[WARN] Índice {idx} partilhado entre {used[idx]} e {label}; "
                  f"{label} será desativado para evitar bloquear a webcam.")
            setattr(args, attr, -1)
        else:
            used[idx] = label

    print(f"[INFO] Iniciado SMART-GOV.HCA com: postura={args.cam_posture}, "
          f"face={args.cam_face}, mãos={args.cam_hands}")

    # --------- carregar modelos ----------
    clf_posture = load(POSTURE_MODEL) if POSTURE_MODEL.exists() else None
    clf_face    = load(FACIAL_MODEL)  if FACIAL_MODEL.exists()  else None
    clf_hand = {
        "Right": load(RIGHT_MODEL) if RIGHT_MODEL.exists() else None,
        "Left":  load(LEFT_MODEL)  if LEFT_MODEL.exists()  else None,
    }

    pose = PoseAnalyzer()
    fat  = FatigueAnalyzer(ear_thresh=0.21)
    hand = HandAnalyzer(mirror=False, auto_swap=True)


    hist_ear    = deque()
    hist_closed = deque()


    hist_ext   = defaultdict(deque)
    hist_speed = defaultdict(deque)
    hist_rest  = defaultdict(deque)
    TH_SPEED_REST = 15.0

    cap_posture = open_cam(args.cam_posture, args.width_posture, args.height_posture, "postura")
    cap_face = open_cam(args.cam_face, args.width_face, args.height_face, "face/fadiga")
    cap_hands = open_cam(args.cam_hands, args.width_hands, args.height_hands, "mãos")

    if not any([cap_posture, cap_face, cap_hands]):
        print("[ERRO] Nenhuma câmara disponível. A sair.")
        return

    # --------- ciclo principal ----------
    while True:
        now = time.time()

        # ---------- POSTURA ----------
        if cap_posture is not None:
            ok_p, frame_p = cap_posture.read()
            if ok_p:
                out_p = pose.process(frame_p)
                frame_p = pose.draw(frame_p, out_p["landmarks"])
                m = out_p["metrics"]
                if m.valid:
                    put_text(frame_p,
                             f"Tronco:{m.trunk_inclination_deg:.1f}  "
                             f"Ombros:{m.shoulder_alignment_deg:.1f}  "
                             f"Cabeça:{m.head_tilt_deg:.1f}",
                             (10, 30))
                    if clf_posture is not None:
                        feats = [[m.trunk_inclination_deg,
                                  m.shoulder_alignment_deg,
                                  m.head_tilt_deg]]
                        pred = clf_posture.predict(feats)[0]
                        p_bad = (float(clf_posture.predict_proba(feats)[0, 1])
                                 if hasattr(clf_posture, "predict_proba") else 0.0)
                        if pred == 1:
                            put_text(frame_p, f"POSTURA MA (p={p_bad:.2f})",
                                     (10, 65), bg=(0, 0, 255))
                        else:
                            put_text(frame_p, f"POSTURA OK (p={p_bad:.2f})",
                                     (10, 65), bg=(0, 200, 0))
                else:
                    put_text(frame_p, "Sem landmarks de pose",
                             (10, 30), color=(0, 0, 255))

                cv2.imshow(f"SMART-GOV.HCA - Postura (cam {args.cam_posture})",
                           frame_p)

        # ---------- FACE ----------
        if cap_face is not None:
            ok_f, frame_f = cap_face.read()
            if ok_f:
                face_lm, m_f = fat.process(frame_f)
                frame_f = fat.draw(frame_f, face_lm)

                if m_f:
                    ear_mean = 0.5 * (m_f.ear_left + m_f.ear_right)
                    hist_ear.append((now, ear_mean))
                    hist_closed.append((now, m_f.eye_closed))
                    while hist_ear and (now - hist_ear[0][0]) > 3.0:
                        hist_ear.popleft()
                    while hist_closed and (now - hist_closed[0][0]) > 3.0:
                        hist_closed.popleft()

                    vals_1s = [v for tt, v in hist_ear if (now - tt) <= 1.0]
                    if len(vals_1s) >= 2:
                        ear_mean_1s = sum(vals_1s) / len(vals_1s)
                        ear_std_1s = (
                            sum((x - ear_mean_1s) ** 2 for x in vals_1s)
                            / (len(vals_1s) - 1)
                        ) ** 0.5
                    else:
                        ear_mean_1s, ear_std_1s = ear_mean, 0.0

                    perclos_3s = 0.0
                    if len(hist_closed) >= 2:
                        closed_time = 0.0
                        pt, pc = hist_closed[0]
                        for tt, cc in list(hist_closed)[1:]:
                            dt = tt - pt
                            if pc:
                                closed_time += dt
                            pt, pc = tt, cc
                        span = hist_closed[-1][0] - hist_closed[0][0]
                        if span > 0:
                            perclos_3s = closed_time / span

                    put_text(
                        frame_f,
                        f"EAR L/R: {m_f.ear_left:.2f}/{m_f.ear_right:.2f} "
                        f"mean1s:{ear_mean_1s:.2f} std1s:{ear_std_1s:.2f}",
                        (10, 20),
                    )
                    put_text(
                        frame_f,
                        f"PERCLOS_3s:{perclos_3s:.2f}  "
                        f"Olhos:{'fechados' if m_f.eye_closed else 'abertos'}",
                        (10, 45),
                    )

                    status_txt = "SEM MODELO"
                    color_bar = (80, 80, 80)
                    if clf_face is not None:
                        feats = [[m_f.ear_left, m_f.ear_right, ear_mean,
                                  ear_mean_1s, ear_std_1s, perclos_3s]]
                        pred = clf_face.predict(feats)[0]
                        p_fad = (float(clf_face.predict_proba(feats)[0, 1])
                                 if hasattr(clf_face, "predict_proba") else 0.0)
                        if pred == 1:
                            status_txt = f"Face: FADIGA (p_fad={p_fad:.2f})"
                            color_bar = (0, 0, 255)
                        else:
                            status_txt = f"Face: OK (p_fad={p_fad:.2f})"
                            color_bar = (0, 200, 0)
                    put_text(frame_f, status_txt, (10, 70), bg=color_bar)
                else:
                    put_text(frame_f, "Sem face detetada",
                             (10, 20), color=(0, 0, 255))

                cv2.imshow(f"SMART-GOV.HCA - Face (cam {args.cam_face})",
                           frame_f)

        # ---------- MÃOS ----------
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
                        for dq in (hist_ext[side], hist_speed[side], hist_rest[side]):
                            while dq and (now - dq[0][0]) > 10.0:
                                dq.popleft()

                        ext_vals = [v for tt, v in hist_ext[side]
                                    if (now - tt) <= 1.0]
                        spd_vals = [v for tt, v in hist_speed[side]
                                    if (now - tt) <= 1.0]
                        ext_mean_1s = (sum(ext_vals) / len(ext_vals)
                                       if ext_vals else m_h.wrist_ext_deg)
                        speed_mean_1s = (sum(spd_vals) / len(spd_vals)
                                         if spd_vals else m_h.speed_px)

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
                                rest_ratio = rest_time / span

                        status_txt = f"{side}: SEM MODELO"
                        color_bar = (80, 80, 80)
                        clf_side = clf_hand.get(side)
                        if clf_side is not None:
                            feats = [[m_h.wrist_ext_deg, m_h.ulnar_dev_deg,
                                      m_h.finger_spread, m_h.speed_px,
                                      ext_mean_1s, speed_mean_1s, rest_ratio]]
                            pred = clf_side.predict(feats)[0]
                            p_risk = (float(clf_side.predict_proba(feats)[0, 1])
                                      if hasattr(clf_side, "predict_proba") else 0.0)
                            if pred == 1:
                                status_txt = f"{side}: RISCO (p={p_risk:.2f})"
                                color_bar = (0, 0, 255)
                            else:
                                status_txt = f"{side}: OK (p={p_risk:.2f})"
                                color_bar = (0, 200, 0)

                        put_text(frame_h, status_txt, (10, y0), bg=color_bar)
                        y0 += 25
                        put_text(frame_h,
                                 f"Ext:{m_h.wrist_ext_deg:.0f}°  "
                                 f"Ulnar:{m_h.ulnar_dev_deg:.0f}°  "
                                 f"Vel:{m_h.speed_px:.0f}px/s  "
                                 f"Rep:{rest_ratio:.2f}",
                                 (10, y0))
                        y0 += 25
                else:
                    put_text(frame_h, "Sem mãos detetadas",
                             (10, 20), color=(0, 0, 255))

                cv2.imshow(f"SMART-GOV.HCA - Mãos (cam {args.cam_hands})",
                           frame_h)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    if cap_posture is not None:
        cap_posture.release()
    if cap_face is not None:
        cap_face.release()
    if cap_hands is not None:
        cap_hands.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
