import cv2, csv, time, argparse
from pathlib import Path

from src.pose_module import PoseAnalyzer
from src.config import CAMERA_POSTURE, FRAME_WIDTH, FRAME_HEIGHT, ROOT

# Caminho do CSV
OUT = ROOT / "data" / "posture_samples.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)


def put_text(img, txt, org, scale=0.6, color=(255,255,255), bg=(0,0,0)):
    (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 2, y - h - 6), (x + w + 2, y + 4), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=CAMERA_POSTURE)
    ap.add_argument("--width", type=int,  default=FRAME_WIDTH)
    ap.add_argument("--height", type=int, default=FRAME_HEIGHT)
    args = ap.parse_args()

    # Abrir câmara
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print(f"[ERRO] Não foi possível abrir a câmara de postura: {args.camera}")
        return

    pose = PoseAnalyzer()

    # Criar CSV se não existir
    write_header = not OUT.exists()
    f = open(OUT, "a", newline="", encoding="utf-8")
    w = csv.writer(f)

    if write_header:
        w.writerow([
            "ts",
            "trunk_deg",
            "shoulder_deg",
            "head_deg",
            "label"         # 1 = boa postura, 2 = má postura
        ])

    print(f"[INFO] A guardar dados de POSTURA em: {OUT} (CSV)")

    # Parâmetros de gravação
    delay_time    = 5000   # 5s antes de gravar
    record_time   = 10000  # 10s de gravação
    save_every_ms = 200    # 0.2s entre amostras (5 Hz)

    current_label = 0
    delay_active = recording = False
    delay_start = record_start = last_save = 0
    saved = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t_ms = int(time.time() * 1000)

            out = pose.process(frame)
            frame = pose.draw(frame, out["landmarks"])
            m = out["metrics"]

            # ---------- Mostrar métricas ----------
            if m.valid:
                put_text(
                    frame,
                    f"Tronco:{m.trunk_inclination_deg:.1f}  "
                    f"Ombros:{m.shoulder_alignment_deg:.1f}  "
                    f"Cabeça:{m.head_tilt_deg:.1f}",
                    (10, 30)
                )
            else:
                put_text(frame, "Sem landmarks de pose", (10, 30), color=(0,0,255))

            # ---------- Overlays ----------
            status = {0:"(OFF)", 1:"[BOA]", 2:"[MÁ]"}
            put_text(
                frame,
                f"Rótulo atual: {status[current_label]}  |  Teclas: 1=BOA  2=MÁ  q=SAIR",
                (10, 60),
                color=(0,255,255)
            )
            put_text(frame, f"Amostras guardadas: {saved}", (10, 90))

            # ---------- Contagem decrescente ----------
            if delay_active:
                remaining = max(0, delay_time - (t_ms - delay_start))
                put_text(frame, f"A iniciar gravação em {remaining/1000:.1f}s", (10, 120), color=(0,200,255))

                if remaining <= 0:
                    delay_active = False
                    recording = True
                    record_start = last_save = t_ms

            # ---------- Gravação ----------
            if recording and m.valid:
                elapsed = t_ms - record_start
                put_text(frame, f"A gravar ({max(0, record_time - elapsed)/1000:.1f}s restantes)", (10, 150), color=(0,255,0))

                if t_ms - last_save >= save_every_ms:
                    ts = int(time.time())

                    w.writerow([
                        ts,
                        f"{float(m.trunk_inclination_deg):.4f}",
                        f"{float(m.shoulder_alignment_deg):.4f}",
                        f"{float(m.head_tilt_deg):.4f}",
                        int(current_label)
                    ])
                    f.flush()

                    saved += 1
                    last_save = t_ms

                if elapsed >= record_time:
                    recording = False
                    current_label = 0

            # ---------- Teclado ----------
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break
            elif k == ord('1'):
                current_label = 1
                delay_active = True
                delay_start = int(time.time() * 1000)
            elif k == ord('2'):
                current_label = 2
                delay_active = True
                delay_start = int(time.time() * 1000)

            cv2.imshow("Recolha Postura (delay + auto-stop)", frame)

    finally:
        f.close()
        cap.release()
        cv2.destroyAllWindows()
        print(f"[OK] Guardado em {OUT}")


if __name__ == "__main__":
    main()
