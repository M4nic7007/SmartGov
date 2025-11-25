import cv2
import numpy as np
from dataclasses import dataclass
from typing import Dict, Any

try:
    import mediapipe as mp
except ImportError as e:
    raise SystemExit("Instale mediapipe. `pip install mediapipe`") from e

from .metrics import angle_ABC, slope

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

@dataclass
class PostureMetrics:
    trunk_inclination_deg: float
    shoulder_alignment_deg: float
    head_tilt_deg: float
    valid: bool

class PoseAnalyzer:
    def __init__(self, min_det=0.6, min_track=0.6):
        self.pose = mp_pose.Pose(
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=min_det,
            min_tracking_confidence=min_track,
        )

    def process(self, frame_bgr) -> Dict[str, Any]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.pose.process(rgb)
        metrics = PostureMetrics(0.0, 0.0, 0.0, False)
        if not res.pose_landmarks:
            return {"landmarks": None, "metrics": metrics}

        lms = res.pose_landmarks.landmark
        idx = {'left_shoulder': 11, 'right_shoulder': 12,
               'left_hip': 23, 'right_hip': 24,
               'nose': 0, 'left_ear': 7, 'right_ear': 8}

        def denorm(l):
            return np.array([l.x*w, l.y*h])

        try:
            LS, RS = denorm(lms[idx['left_shoulder']]), denorm(lms[idx['right_shoulder']])
            LH, RH = denorm(lms[idx['left_hip']]), denorm(lms[idx['right_hip']])
            LE, RE = denorm(lms[idx['left_ear']]), denorm(lms[idx['right_ear']])
        except Exception:
            return {"landmarks": res.pose_landmarks, "metrics": metrics}

        mid_sh = (LS + RS)/2.0
        mid_hip = (LH + RH)/2.0

        trunk_slope = slope(mid_hip, mid_sh)  # graus vs horizontal
        trunk_inclination = abs(90.0 - abs(trunk_slope))

        shoulder_align = abs(slope(RS, LS))
        head_tilt = abs(slope(RE, LE))

        metrics = PostureMetrics(
            trunk_inclination_deg=float(trunk_inclination),
            shoulder_alignment_deg=float(shoulder_align),
            head_tilt_deg=float(head_tilt),
            valid=True
        )
        return {"landmarks": res.pose_landmarks, "metrics": metrics}

    @staticmethod
    def draw(frame_bgr, landmarks):
        if landmarks:
            mp_drawing.draw_landmarks(
                frame_bgr, landmarks, mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style()
            )
        return frame_bgr
