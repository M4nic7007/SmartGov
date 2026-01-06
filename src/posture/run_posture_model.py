# src/posture/run_posture_model.py
import cv2
import argparse
from pathlib import Path
from joblib import load

from src.pose_module import PoseAnalyzer
from src.config import CAMERA_POSTURE, FRAME_WIDTH, FRAME_HEIGHT

ROOT  = Path(__file__).resolve().parents[2]
MODEL = ROOT / "outputs" / "posture_model.pkl"


def put_text(img, txt, org, scale=0.6, color=(255, 255, 255), bg=(0, 0, 0)):
    (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 2, y - h - 6), (x + w + 2, y + 4), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def open_source(camera: int = CAMERA_POSTURE,
                video: str | None = None,
                width: int = FRAME_WIDTH,
                height: int = FRAME_HEIGHT):
    """Abre câmara ou vídeo; devolve cap ou None."""
    if video:
        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            print(f"[ERRO] Não foi possível abrir vídeo '{video}'.")
            return None
        print(f"[INFO] A ler vídeo de '{video}'.")
        return cap

    cap = cv2.VideoCapture(camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print(f"[ERRO] Não foi possível abrir câmara {camera} para postura.")
        return None

    print(f"[INFO] Câmara {camera} (Postura) aberta.")
    return cap


def posture_row_from_frame(frame, pose: PoseAnalyzer, clf, ts: int):
    """
    Devolve row no formato do posture_samples.csv:
    ts,trunk_deg,shoulder_deg,head_deg,label

    label: 1 = BOA, 2 = MÁ
    (O teu modelo dá pred 0=boa, 1=má)
    """
    out = pose.process(frame)
    m = out["metrics"]

    if not m.valid:
        return None, out

    feats = [[
        float(m.trunk_inclination_deg),
        float(m.shoulder_alignment_deg),
        float(m.head_tilt_deg),
    ]]

    pred = int(clf.predict(feats)[0])  # 0=boa, 1=má
    label = 2 if pred == 1 else 1

    row = {
        "ts": int(ts),
        "trunk_deg": float(m.trunk_inclination_deg),
        "shoulder_deg": float(m.shoulder_alignment_deg),
        "head_deg": float(m.head_tilt_deg),
        "label": int(label),
    }

    return row, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=CAMERA_POSTURE,
                    help="Índice da câmara (ignorado se --video for usado)")
    ap.add_argument("--video", type=str, default=None,
                    help="Ficheiro de vídeo em vez de câmara")
    ap.add_argument("--width", type=int, default=FRAME_WIDTH)
    ap.add_argument("--height", type=int, default=FRAME_HEIGHT)
    args = ap.parse_args()

    # modelo + analisador
    if not MODEL.exists():
        print(f"[ERRO] Modelo de postura não encontrado em {MODEL}")
        return

    clf = load(MODEL)
    pose = PoseAnalyzer()

    # fonte de vídeo
    cap = open_source(args.camera, args.video, args.width, args.height)
    if cap is None:
        print("[ERRO] Fonte de vídeo indisponível. A sair.")
        return

    print("[INFO] A correr modelo de postura... (q para sair)")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[WARN] Sem frame da fonte de vídeo. A sair.")
            break

        ts = int(__import__("time").time())
        row, out = posture_row_from_frame(frame, pose, clf, ts)

        frame = pose.draw(frame, out["landmarks"])

        if row is not None:
            # label: 1=BOA, 2=MÁ
            status = "MÁ" if row["label"] == 2 else "BOA"
            color  = (0, 0, 255) if row["label"] == 2 else (0, 200, 0)

            put_text(frame, f"Postura: {status}", (10, 30), bg=color)
            put_text(
                frame,
                f"Tronco:{row['trunk_deg']:.1f}  "
                f"Ombros:{row['shoulder_deg']:.1f}  "
                f"Cabeça:{row['head_deg']:.1f}",
                (10, 60),
            )
        else:
            put_text(frame, "Sem landmarks de pose", (10, 30), color=(0, 0, 255))

        cv2.imshow("SMART-GOV.HCA - Postura (Modelo)", frame)
        if cv2.waitKey(1 if args.video is None else 20) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Terminou run_posture_model.")


if __name__ == "__main__":
    main()
