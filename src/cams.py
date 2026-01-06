import cv2
import time

MAX_CAMERAS = 12
FRAME_W = 640
FRAME_H = 480

OPEN_TIMEOUT_S = 2.0      # tempo máximo a tentar “abrir”
READ_TIMEOUT_S = 2.0      # tempo máximo a tentar ler frames
READ_OK_FRAMES = 2        # nº de frames válidos para considerar “ok”


def try_open_camera(idx: int):
    # DirectShow costuma ser o mais estável no Windows
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)

    # definir resolução (algumas cams ignoram, mas ok)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def warmup_read(cap, idx: int) -> bool:
    """Tenta obter alguns frames válidos num timeout curto."""
    t0 = time.time()
    ok_count = 0

    while time.time() - t0 < READ_TIMEOUT_S:
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            ok_count += 1
            if ok_count >= READ_OK_FRAMES:
                return True
        time.sleep(0.05)

    return False


def main():
    print("\n[INFO] Scanner de câmaras (anti-freeze)")
    print("[INFO] Teclas: Q = próxima câmara | ESC = sair\n")

    for idx in range(MAX_CAMERAS):
        print(f"[TEST] Câmara {idx}...")

        t0 = time.time()
        cap = try_open_camera(idx)

        # timeout de abertura (isOpened pode demorar a refletir, por isso limitamos tempo)
        while (time.time() - t0) < OPEN_TIMEOUT_S and not cap.isOpened():
            time.sleep(0.05)

        if not cap.isOpened():
            print(f"  ❌ Não abriu (timeout).")
            cap.release()
            continue

        # tentar ler frames
        if not warmup_read(cap, idx):
            print(f"  ⚠️ Abriu mas não deu frames (provável bloqueio/driver). A saltar.")
            cap.release()
            continue

        print(f"  ✅ OK. A mostrar. (Q para avançar)")

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                frame = None

            if frame is None:
                # fallback visual
                frame = (255 * (0 * (cv2.UMat(1, 1, cv2.CV_8UC3)))).get()

            # overlay
            if frame is not None and hasattr(frame, "shape"):
                cv2.putText(
                    frame,
                    f"CAMERA INDEX: {idx}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow("Camera Scanner", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == 27:  # ESC
                cap.release()
                cv2.destroyAllWindows()
                print("\n[INFO] Terminado pelo utilizador.")
                return

        cap.release()
        cv2.destroyAllWindows()
        time.sleep(0.25)

    print("\n[INFO] Scanner terminado.")


if __name__ == "__main__":
    main()
