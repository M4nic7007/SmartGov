# src/face/collect_facial_data.py
import cv2, csv, time
from pathlib import Path

from src.fatigue_module import FatigueAnalyzer, FatigueState, fatigue_row
from src.config import (
    CAMERA_FACE,
    FRAME_WIDTH, FRAME_HEIGHT,
    EAR_THRESHOLD, WIN_PERCLOS, WIN_STATS,
    ROOT
)

OUT = ROOT / "data" / "facial_samples.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)


def put_text(img, txt, org, scale=0.6, color=(255,255,255), bg=(0,0,0)):
    (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x-2, y-h-6), (x+w+2, y+4), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def main():
    # ---------- Abrir câmara ----------
    cap = cv2.VideoCapture(CAMERA_FACE)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print(f"[ERRO] Não foi possível abrir a câmara facial: {CAMERA_FACE}")
        return

    # ---------- Fatigue Analyzer + State ----------
    fat = FatigueAnalyzer(ear_thresh=EAR_THRESHOLD)
    state = FatigueState(win_1s=WIN_STATS, win_3s=WIN_PERCLOS)

    # ---------- CSV ----------
    write_header = not OUT.exists()
    f = open(OUT, "a", newline="", encoding="utf-8")
    w = csv.writer(f)

    if write_header:
        w.writerow([
            "ts", "ear_left", "ear_right", "ear_mean",
            "ear_mean_1s", "ear_std_1s", "perclos_3s",
            "eye_closed", "label"
        ])

    print(f"[INFO] A guardar dados faciais em: {OUT} (CSV)")

    # ---------- Rótulo & timers ----------
    current_label = 0
    delay_time = 5000
    record_time = 10000
    save_every_ms = 200

    delay_active = recording = False
    delay_start = record_start = last_save = 0
    saved = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            now = time.time()
            now_ms = int(now * 1000)
            ts = int(now)

            face_lm, m = fat.process(frame)
            frame = fat.draw(frame, face_lm)

            row = fatigue_row(ts, m, state)

            # ---------- Overlays ----------
            if face_lm is not None:
                put_text(frame, f"EAR L/R: {row['ear_left']:.2f} / {row['ear_right']:.2f}", (10, 30))
                put_text(frame, f"mean1s:{row['ear_mean_1s']:.2f}  std1s:{row['ear_std_1s']:.2f}", (10, 55))
                put_text(frame, f"PERCLOS:{row['perclos_3s']:.2f}", (10, 80))
            else:
                put_text(frame, "Sem face detectada", (10, 30), color=(0,0,255))

            status_map = {0: "(OFF)", 1: "[OK]", 2: "[FADIGA]"}
            put_text(frame, f"Rótulo atual: {status_map[current_label]}", (10, 110))
            put_text(frame, f"Amostras guardadas: {saved}", (10, 135))

            # ---------- Delay ----------
            if delay_active:
                remaining = max(0, delay_time - (now_ms - delay_start))
                put_text(frame, f"A iniciar em {remaining/1000:.1f}s", (10, 165), color=(0,200,255))
                if remaining <= 0:
                    delay_active = False
                    recording = True
                    record_start = last_save = now_ms

            # ---------- Gravação ----------
            if recording and face_lm is not None:
                elapsed = now_ms - record_start
                put_text(frame, f"A gravar ({max(0, record_time-elapsed)/1000:.1f}s)", (10, 190), color=(0,255,0))

                if now_ms - last_save >= save_every_ms:
                    w.writerow([
                        row["ts"],
                        f"{row['ear_left']:.4f}", f"{row['ear_right']:.4f}", f"{row['ear_mean']:.4f}",
                        f"{row['ear_mean_1s']:.4f}", f"{row['ear_std_1s']:.4f}", f"{row['perclos_3s']:.4f}",
                        int(row["eye_closed"]),
                        int(current_label)
                    ])
                    f.flush()
                    saved += 1
                    last_save = now_ms

                if elapsed >= record_time:
                    recording = False
                    current_label = 0

            cv2.imshow("Recolha Facial (SMART-GOV.HCA)", frame)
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

    finally:
        f.close()
        cap.release()
        cv2.destroyAllWindows()

    print(f"[OK] Guardado em {OUT}")


if __name__ == "__main__":
    main()
