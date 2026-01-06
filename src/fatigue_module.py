import cv2
import numpy as np
from dataclasses import dataclass

try:
    import mediapipe as mp
except ImportError as e:
    raise SystemExit("Instale mediapipe. `pip install mediapipe`") from e

mp_face = mp.solutions.face_mesh

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE  = [263, 387, 385, 362, 380, 373]


def ear_from_points(pts):
    p1, p2, p3, p4, p5, p6 = [np.array(p, float) for p in pts]
    vert = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    horiz = 2.0 * np.linalg.norm(p1 - p4)
    if horiz == 0:
        return 0.0
    return float(vert / horiz)


@dataclass
class FatigueMetrics:
    ear_left: float
    ear_right: float
    eye_closed: bool | None  # None = sem face / sem medida


class FatigueAnalyzer:
    def __init__(self, min_det=0.8, min_track=0.8, ear_thresh=0.21):
        self.mesh = mp_face.FaceMesh(
            refine_landmarks=True,
            max_num_faces=1,
            min_detection_confidence=min_det,
            min_tracking_confidence=min_track
        )
        self.ear_thresh = float(ear_thresh)

    def close(self):
        try:
            self.mesh.close()
        except Exception:
            pass

    def process(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.mesh.process(rgb)

        if not res.multi_face_landmarks:
            return None, FatigueMetrics(0.0, 0.0, None)

        lms = res.multi_face_landmarks[0].landmark

        def denorm(i):
            li = lms[i]
            return np.array([li.x * w, li.y * h])

        reye = [denorm(i) for i in RIGHT_EYE]
        leye = [denorm(i) for i in LEFT_EYE]

        ear_r = ear_from_points([reye[0], reye[1], reye[2], reye[3], reye[4], reye[5]])
        ear_l = ear_from_points([leye[0], leye[1], leye[2], leye[3], leye[4], leye[5]])

        closed = (ear_r < self.ear_thresh) and (ear_l < self.ear_thresh)
        return res.multi_face_landmarks[0], FatigueMetrics(float(ear_l), float(ear_r), bool(closed))

    @staticmethod
    def draw(frame_bgr, face_landmarks):
        if face_landmarks is None:
            return frame_bgr
        mp.solutions.drawing_utils.draw_landmarks(
            frame_bgr,
            face_landmarks,
            mp_face.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_tesselation_style()
        )
        return frame_bgr
