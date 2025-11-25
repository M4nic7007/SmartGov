import cv2, csv, time
from collections import deque
from pathlib import Path
from src.fatigue_module import FatigueAnalyzer


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "facial_samples.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)

def put_text(img, txt, org, scale=0.6, color=(255,255,255), bg=(0,0,0)):
    (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x-2, y-h-6), (x+w+2, y+4), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    fat = FatigueAnalyzer(ear_thresh=0.21)
    write_header = not OUT.exists()
    f = open(OUT, "a", newline="", encoding="utf-8")
    w = csv.writer(f)
    if write_header:
        w.writerow([
            "ts","ear_left","ear_right","ear_mean",
            "ear_mean_1s","ear_std_1s","perclos_3s","eye_closed","label"
        ])  # label: 1=alerta/ok, 2=fadiga

    print(f"[INFO] A guardar dados em: {OUT}")

    buf_ears, buf_closed = deque(), deque()
    current_label = 0
    delay_time, record_time = 5000, 10000
    save_every_ms = 200
    delay_active = recording = False
    delay_start = record_start = last_save = 0
    saved = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.time()
        now_ms = int(t * 1000)

        face_lm, m = fat.process(frame)
        frame = fat.draw(frame, face_lm)

        if m:
            ear_mean = 0.5 * (m.ear_left + m.ear_right)
            buf_ears.append((t, ear_mean))
            buf_closed.append((t, m.eye_closed))
            while buf_ears and (t - buf_ears[0][0]) > 3.0:
                buf_ears.popleft()
            while buf_closed and (t - buf_closed[0][0]) > 3.0:
                buf_closed.popleft()

            vals_1s = [v for tt, v in buf_ears if (t - tt) <= 1.0]
            if len(vals_1s) >= 2:
                ear_mean_1s = sum(vals_1s) / len(vals_1s)
                ear_std_1s = (sum((x - ear_mean_1s) ** 2 for x in vals_1s) / (len(vals_1s) - 1)) ** 0.5
            else:
                ear_mean_1s, ear_std_1s = ear_mean, 0.0

            perclos_3s = 0.0
            if len(buf_closed) >= 2:
                closed_time = 0.0
                prev_t, prev_c = buf_closed[0]
                for tt, cc in list(buf_closed)[1:]:
                    dt = tt - prev_t
                    if prev_c:
                        closed_time += dt
                    prev_t, prev_c = tt, cc
                win_span = buf_closed[-1][0] - buf_closed[0][0]
                if win_span > 0:
                    perclos_3s = closed_time / win_span
        else:
            ear_mean = ear_mean_1s = ear_std_1s = perclos_3s = 0.0

        # overlays
        if m:
            put_text(frame, f"EAR L/R: {m.ear_left:.2f}/{m.ear_right:.2f} | mean1s:{ear_mean_1s:.2f} std1s:{ear_std_1s:.2f}", (10, 30))
            put_text(frame, f"PERCLOS_3s: {perclos_3s:.2f} | Olhos: {'FECHADOS' if m.eye_closed else 'abertos'}", (10, 60))
        else:
            put_text(frame, "Sem face detectada", (10, 30), color=(0, 0, 255))

        status = {0: "(OFF)", 1: "[OK/alerta]", 2: "[FADIGA]"}
        put_text(frame, f"Rotulo atual: {status[current_label]}  |  Teclas: 1=OK  2=FADIGA  q=SAIR", (10, 90), color=(0, 255, 255))
        put_text(frame, f"Amostras guardadas: {saved}", (10, 120))

        # countdowns
        if delay_active:
            remaining = max(0, delay_time - (now_ms - delay_start))
            put_text(frame, f"A iniciar gravacao em {remaining / 1000:.1f}s", (10, 150), color=(0, 200, 255))
            if remaining <= 0:
                delay_active = False
                recording = True
                record_start = now_ms
                last_save = now_ms

        if recording and m:
            elapsed = now_ms - record_start
            remaining_rec = max(0, record_time - elapsed)
            put_text(frame, f"A gravar ({remaining_rec / 1000:.1f}s restantes)", (10, 180), color=(0, 255, 0))
            if now_ms - last_save >= save_every_ms:
                w.writerow([
                    int(time.time()),
                    f"{m.ear_left:.4f}", f"{m.ear_right:.4f}", f"{ear_mean:.4f}",
                    f"{ear_mean_1s:.4f}", f"{ear_std_1s:.4f}", f"{perclos_3s:.4f}",
                    int(m.eye_closed), current_label
                ])
                f.flush()
                saved += 1
                last_save = now_ms
            if elapsed >= record_time:
                recording = False
                current_label = 0

        cv2.imshow("Recolha Fadiga Facial (delay+auto-stop)", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("1"):
            current_label = 1
            delay_active = True
            delay_start = int(time.time() * 1000)
            recording = False
        elif k == ord("2"):
            current_label = 2
            delay_active = True
            delay_start = int(time.time() * 1000)
            recording = False

    f.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"[OK] Guardado em {OUT}")

if __name__ == "__main__":
    main()
