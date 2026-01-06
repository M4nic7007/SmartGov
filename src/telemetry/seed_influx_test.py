import time
from src.telemetry.influx_writer import InfluxWriter, load_influx_env

def main():
    env = load_influx_env()
    w = InfluxWriter(env)

    ts = int(time.time())

    subject = "S00"
    camera = "seed"
    model = "seed_v2"

    # FACE
    w.write_point(
        module="face",
        subject=subject,
        camera=camera,
        model=model,
        fields={
            "ear_left": 0.11,
            "ear_right": 0.22,
            "ear_mean": 0.165,
            "ear_mean_1s": 0.16,
            "ear_std_1s": 0.02,
            "perclos_3s": 0.33,
            "eye_closed": 0,
            "label": 2,
            "p_fatigue": 0.87,
        },
        ts=ts,
    )

    # POSTURE
    w.write_point(
        module="posture",
        subject=subject,
        camera=camera,
        model=model,
        fields={
            "trunk_deg": 18.5,
            "shoulder_deg": 4.1,
            "head_deg": 12.0,
            "label": 1,
            "p_bad_posture": 0.12,
        },
        ts=ts,
    )

    # HAND LEFT
    w.write_point(
        module="hand_left",
        subject=subject,
        camera=camera,
        model=model,
        fields={
            "wrist_ext": -12.0,
            "ulnar_dev": 5.0,
            "finger_spread": 0.05,
            "speed": 23.0,
            "ext_mean_1s": -11.5,
            "speed_mean_1s": 20.0,
            "rest_ratio": 0.2,
            "label": 2,
            "p_risk": 0.91,
        },
        ts=ts,
    )

    # HAND RIGHT
    w.write_point(
        module="hand_right",
        subject=subject,
        camera=camera,
        model=model,
        fields={
            "wrist_ext": -5.0,
            "ulnar_dev": 12.0,
            "finger_spread": 0.06,
            "speed": 8.0,
            "ext_mean_1s": -6.0,
            "speed_mean_1s": 9.0,
            "rest_ratio": 0.8,
            "label": 1,
            "p_risk": 0.10,
        },
        ts=ts,
    )

    w.close()
    print("OK - seed escrito em", ts)

if __name__ == "__main__":
    main()
