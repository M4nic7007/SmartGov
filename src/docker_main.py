import time
from pathlib import Path

from src.realtime_engine import EngineConfig, RealtimeEngine


def main():
    runtime_dir = Path("runtime")
    runtime_dir.mkdir(parents=True, exist_ok=True)

    cfg = EngineConfig(
        hz=5.0,
        subject="docker",
        camera_face_tag="frontal",
        camera_posture_tag="lateral",
        camera_hands_tag="top",
        retry_seconds=3.0,
    )

    engine = RealtimeEngine(cfg, dummy_mode=True)

    try:
        engine.start()
        while True:
            engine.step(show_video=False, draw_overlays=False, do_sleep=True)
    except KeyboardInterrupt:
        print("Stopping SmartGov...")
    finally:
        engine.stop()
        engine.close()


if __name__ == "__main__":
    main()