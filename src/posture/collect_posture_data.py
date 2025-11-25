import cv2, csv, time
from pathlib import Path
from src.pose_module import PoseAnalyzer 


ROOT = Path(__file__).resolve().parents[2]
OUT  = ROOT / "data" / "posture_samples.csv"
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

    pose = PoseAnalyzer()
    write_header = not OUT.exists()
    f = open(OUT, "a", newline="", encoding="utf-8")
    w = csv.writer(f)
    if write_header:
        w.writerow(["ts","trunk_deg","shoulder_deg","head_deg","label"])  # 1=boa, 2=má

    current_label = 0
    save_every_ms = 200
    delay_time    = 5000   # 5 s
    record_time   = 10000  # 10 s
    delay_active = False
    recording    = False
    delay_start = record_start = last_save = 0
    saved = 0

    while True:
        ok, frame = cap.read()
        if not ok: break
        now = int(time.time() * 1000)

        out = pose.process(frame)
        frame = pose.draw(frame, out["landmarks"])

        if out["metrics"].valid:
            m = out["metrics"]
            put_text(frame, f"Tronco:{m.trunk_inclination_deg:.1f}  Ombros:{m.shoulder_alignment_deg:.1f}  Cabeca:{m.head_tilt_deg:.1f}", (10,30))
        else:
            put_text(frame, "Sem landmarks de pose", (10,30), color=(0,0,255))

        status = {0:"(OFF)", 1:"[BOA]", 2:"[MA]"}
        put_text(frame, f"Rotulo atual: {status[current_label]}  |  Teclas: 1=BOA  2=MA  q=SAIR", (10,60), color=(0,255,255))
        put_text(frame, f"Amostras guardadas: {saved}", (10,90))

        if delay_active:
            remaining = max(0, delay_time - (now - delay_start))
            put_text(frame, f"A iniciar gravacao em {remaining/1000:.1f}s", (10,120), color=(0,200,255))
            if remaining <= 0:
                delay_active = False
                recording = True
                record_start = last_save = now

        if recording and out["metrics"].valid:
            elapsed = now - record_start
            put_text(frame, f"A gravar ({max(0,record_time-elapsed)/1000:.1f}s restantes)", (10,150), color=(0,255,0))
            if now - last_save >= save_every_ms:
                m = out["metrics"]
                w.writerow([int(time.time()),
                            f"{m.trunk_inclination_deg:.4f}",
                            f"{m.shoulder_alignment_deg:.4f}",
                            f"{m.head_tilt_deg:.4f}",
                            current_label])
                f.flush()
                saved += 1
                last_save = now
            if elapsed >= record_time:
                recording = False
                current_label = 0

        cv2.imshow("Recolha Postura (delay+auto-stop)", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'): break
        elif k == ord('1'):
            current_label = 1; delay_active = True; delay_start = int(time.time()*1000); recording = False
        elif k == ord('2'):
            current_label = 2; delay_active = True; delay_start = int(time.time()*1000); recording = False

    f.close(); cap.release(); cv2.destroyAllWindows()
    print(f"[OK] Guardado em {OUT}")

if __name__ == "__main__":
    main()
