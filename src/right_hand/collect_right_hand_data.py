# src/right_hand/collect_right_hand_data.py
import cv2, csv, time, argparse
from collections import deque, defaultdict
from pathlib import Path

from src.hand_module import HandAnalyzer
from src.config import (
    CAMERA_HANDS,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    ROOT,
    TH_SPEED_REST,   # <- vem agora do config
)

# Caminho do CSV
OUT = ROOT / "data" / "hand_right_samples.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)


def put_text(img, txt, org, scale=0.6, color=(255, 255, 255), bg=(0, 0, 0)):
    (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 2, y - h - 6), (x + w + 2, y + 4), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


# ---------- abertura robusta ----------
def try_open(index, width, height, backend, use_mjpg=True, warmup=20):
    import time
    api = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}.get(backend, cv2.CAP_ANY)

    cap = cv2.VideoCapture(index, api)
    if use_mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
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
    indices = [camera_arg] if camera_arg >= 0 else [0, 1, 2, 3, 4]

    for idx, backend, use_mjpg in itertools.product(indices, ["dshow", "msmf"], [True, False]):
        cap = try_open(idx, width, height, backend, use_mjpg=use_mjpg)
        if cap is not None:
            print(f"[INFO] Câmara OK: index={idx} backend={backend} mjpg={use_mjpg}")
            return cap

    raise RuntimeError("Nenhuma combinação index/backend/codec deu vídeo válido.")


# ---------- MAIN ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=CAMERA_HANDS)
    ap.add_argument("--width", type=int, default=FRAME_WIDTH)
    ap.add_argument("--height", type=int, default=FRAME_HEIGHT)
    ap.add_argument("--mirror", action="store_true", default=True)
    ap.add_argument("--no-mirror", dest="mirror", action="store_false")
    ap.add_argument("--no-autoswap", dest="autoswap", action="store_false", default=True)
    args = ap.parse_args()

    cap = open_cam_auto(args.camera, args.width, args.height)

    # Importante: manter auto_swap=True para separar Left/Right
    hand = HandAnalyzer(mirror=args.mirror, auto_swap=args.autoswap)

    # CSV
    write_header = not OUT.exists()
    f = open(OUT, "a", newline="", encoding="utf-8")
    w = csv.writer(f)

    if write_header:
        w.writerow([
            "ts",
            "wrist_ext_deg",
            "ulnar_dev_deg",
            "finger_spread",
            "speed_px",
            "ext_mean_1s",
            "speed_mean_1s",
            "rest_ratio",
            "label"
        ])

    print(f"[INFO] A guardar dados da MÃO DIREITA em: {OUT}")

    # Sistema de captura
    delay_time = 5000
    record_time = 10000
    save_every_ms = 200

    current_label = 0
    delay_active = recording = False
    delay_start = record_start = last_save = 0
    saved = 0

    # Buffers
    hist_ext = defaultdict(deque)
    hist_speed = defaultdict(deque)
    hist_rest = defaultdict(deque)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        t = time.time()
        now_ms = int(t * 1000)

        obs_list = hand.process(frame)
        frame = hand.draw(frame, obs_list)

        right_obs = [o for o in obs_list if o.handedness == "Right"]

        if right_obs:
            obs = right_obs[0]
            m = obs.metrics
            side = "Right"

            # atualizar históricos
            hist_ext[side].append((t, m.wrist_ext_deg))
            hist_speed[side].append((t, m.speed_px))
            hist_rest[side].append((t, m.speed_px < TH_SPEED_REST))

            for dq in (hist_ext[side], hist_speed[side], hist_rest[side]):
                while dq and (t - dq[0][0]) > 10.0:
                    dq.popleft()

            ext_vals = [v for tt, v in hist_ext[side] if (t - tt) <= 1.0]
            spd_vals = [v for tt, v in hist_speed[side] if (t - tt) <= 1.0]

            ext_mean_1s = sum(ext_vals) / len(ext_vals) if ext_vals else m.wrist_ext_deg
            speed_mean_1s = sum(spd_vals) / len(spd_vals) if spd_vals else m.speed_px

            # rest ratio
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

            # Mostrar métricas
            put_text(
                frame,
                f"Right: Ext:{m.wrist_ext_deg:.0f}°  Ulnar:{m.ulnar_dev_deg:.0f}°  "
                f"Vel:{m.speed_px:.0f}px/s  Rep:{rest_ratio:.2f}",
                (10, 30)
            )

            # Guardar CSV
            if recording and (now_ms - last_save >= save_every_ms):
                w.writerow([
                    int(time.time()),
                    f"{m.wrist_ext_deg:.4f}",
                    f"{m.ulnar_dev_deg:.4f}",
                    f"{m.finger_spread:.6f}",
                    f"{m.speed_px:.4f}",
                    f"{ext_mean_1s:.4f}",
                    f"{speed_mean_1s:.4f}",
                    f"{rest_ratio:.4f}",
                    current_label
                ])
                f.flush()
                saved += 1
                last_save = now_ms

        else:
            put_text(frame, "Sem mão direita detetada", (10, 30), color=(0, 0, 255))

        # ---------- Overlays ----------
        status = {0: "(OFF)", 1: "[OK]", 2: "[RISCO]"}
        put_text(frame, f"Rótulo: {status[current_label]}  |  Teclas: 1=OK 2=RISCO q=SAIR",
                 (10, 120), color=(0, 255, 255))
        put_text(frame, f"Amostras guardadas: {saved}", (10, 150))

        # countdown
        if delay_active:
            remaining = max(0, delay_time - (now_ms - delay_start))
            put_text(frame, f"A iniciar em {remaining/1000:.1f}s", (10, 180), color=(0, 200, 255))
            if remaining <= 0:
                delay_active = False
                recording = True
                record_start = last_save = now_ms

        # gravação ativa
        if recording:
            elapsed = now_ms - record_start
            put_text(frame, f"A gravar ({max(0,record_time-elapsed)/1000:.1f}s rest.)",
                     (10, 210), color=(0,255,0))
            if elapsed >= record_time:
                recording = False
                current_label = 0

        # teclado
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("1"):
            current_label = 1
            delay_active = True
            delay_start = int(time.time() * 1000)
        elif k == ord("2"):
            current_label = 2
            delay_active = True
            delay_start = int(time.time() * 1000)

        cv2.imshow("Recolha Mão Direita (auto-delay + auto-stop)", frame)

    f.close()
    cap.release()
    cv2.destroyAllWindows()

    print(f"[OK] Guardado em {OUT}")


if __name__ == "__main__":
    main()
