# src/hand_module.py
import time
import cv2
import numpy as np
import mediapipe as mp
from dataclasses import dataclass

mp_hands = mp.solutions.hands
draw_utils = mp.solutions.drawing_utils
draw_styles = mp.solutions.drawing_styles


@dataclass
class HandMetrics:
    valid: bool
    wrist_ext: float = 0.0      # degrees (proxy)
    ulnar_dev: float = 0.0      # 0..180
    finger_spread: float = 0.0  # ~0..1 (normalizado)
    speed: float = 0.0          # px/s


@dataclass
class HandObservation:
    handedness: str      # "Left" | "Right"
    landmarks: object    # mediapipe LandmarkList
    metrics: HandMetrics


class HandAnalyzer:
    def __init__(
        self,
        mirror: bool = False,
        auto_swap: bool = True,
        min_det: float = 0.5,
        min_track: float = 0.5,
    ):
        """
        mirror=True     -> input frame é espelhado (ex: Camo) e queremos compensar.
        auto_swap=True  -> força Left/Right com base na posição x da mão na imagem.
        """
        self.mirror = mirror
        self.auto_swap = auto_swap

        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=min_det,
            min_tracking_confidence=min_track,
            model_complexity=1,
        )

        # histórico para velocidade (centro da palma) por mão
        self.prev = {
            "Left":  {"center": None, "t": None},
            "Right": {"center": None, "t": None},
        }

    # ---------- geometry helper ----------
    @staticmethod
    def _signed_angle_deg(v1, v2) -> float:
        """Ângulo assinado entre v1 e v2 em graus, intervalo [-180, 180]."""
        a1 = np.arctan2(float(v1[1]), float(v1[0]))
        a2 = np.arctan2(float(v2[1]), float(v2[0]))
        deg = np.degrees(a1 - a2)
        if deg > 180.0:
            deg -= 360.0
        if deg < -180.0:
            deg += 360.0
        return float(deg)

    def _metrics_from_landmarks(self, pts: np.ndarray, w: int, h: int, side: str):
        """
        pts: (21,2) em pixels

        Computa proxies estáveis para:
        - wrist_ext (deg): extensão/flexão via offset vertical WRIST vs MIDDLE_MCP
        - ulnar_dev (0..180): desvio ulnar/radial via eixo transversal da palma
        - finger_spread (~0..1): distância index_mcp <-> pinky_mcp normalizada por largura da frame
        """
        WRIST      = 0
        INDEX_MCP  = 5
        PINKY_MCP  = 17
        MIDDLE_MCP = 9

        wrist = pts[WRIST]
        idx   = pts[INDEX_MCP]
        pky   = pts[PINKY_MCP]
        mid   = pts[MIDDLE_MCP]

        # ---------- Ulnar / radial deviation ----------
        palm_axis = (idx - pky)               # eixo transversal
        horiz = np.array([1.0, 0.0], dtype=np.float32)

        ulnar_signed = self._signed_angle_deg(palm_axis, horiz)   # [-180, 180]
        base = float(np.clip(abs(ulnar_signed), 0.0, 180.0))       # 0..180

        # Normalização para ter "0 ~ neutro" em ambos os lados (proxy)
        # Mantém a tua lógica, mas com clamp final.
        if side == "Left":
            ulnar_dev = float(np.clip(180.0 - base, 0.0, 180.0))
        else:
            ulnar_dev = float(np.clip(base, 0.0, 180.0))

        # ---------- Wrist extension / flexion (proxy) ----------
        # y aumenta para baixo:
        # mid acima do wrist => dy positivo => extensão (+)
        dy = float(wrist[1] - mid[1])
        wrist_ext = (dy / max(float(h), 1.0)) * 240.0
        wrist_ext = float(np.clip(wrist_ext, -120.0, 120.0))

        # ---------- Finger spread ----------
        finger_spread = float(np.linalg.norm(idx - pky) / (max(float(w), 1.0) + 1e-6))
        finger_spread = float(np.clip(finger_spread, 0.0, 1.5))

        return wrist_ext, ulnar_dev, finger_spread

    # ---------- main processing ----------
    def process(self, frame):
        """Devolve lista de HandObservation (0, 1 ou 2 mãos)."""
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)

        if not res.multi_hand_landmarks or not res.multi_handedness:
            # não reseta o prev: assim, quando a mão voltar, speed volta a ser realista
            return []

        observations = []

        for lm, cls in zip(res.multi_hand_landmarks, res.multi_handedness):
            side_raw = cls.classification[0].label  # "Left"/"Right"

            pts = np.array([[p.x * w, p.y * h] for p in lm.landmark], dtype=np.float32)

            # definir side final (auto_swap + mirror)
            wrist_x = float(pts[0][0])
            if self.auto_swap:
                if self.mirror:
                    side = "Right" if wrist_x < (w / 2) else "Left"
                else:
                    side = "Right" if wrist_x > (w / 2) else "Left"
            else:
                side = side_raw

            wrist_ext, ulnar_dev, finger_spread = self._metrics_from_landmarks(pts, w, h, side)

            # velocidade do centro da palma
            center = (pts[0] + pts[9]) / 2.0  # WRIST e MIDDLE_MCP
            t_now = time.time()

            speed = 0.0
            prev_c = self.prev[side]["center"]
            prev_t = self.prev[side]["t"]
            if prev_c is not None and prev_t is not None:
                dt = t_now - float(prev_t)
                if dt > 1e-6:
                    speed = float(np.linalg.norm(center - prev_c) / dt)

            self.prev[side]["center"] = center
            self.prev[side]["t"] = t_now

            observations.append(
                HandObservation(
                    handedness=side,
                    landmarks=lm,
                    metrics=HandMetrics(
                        valid=True,
                        wrist_ext=wrist_ext,
                        ulnar_dev=ulnar_dev,
                        finger_spread=finger_spread,
                        speed=speed,
                    ),
                )
            )

        return observations

    # ---------- drawing ----------
    def draw(self, frame, observations):
        if not observations:
            return frame
        for obs in observations:
            draw_utils.draw_landmarks(
                frame,
                obs.landmarks,
                mp_hands.HAND_CONNECTIONS,
                draw_styles.get_default_hand_landmarks_style(),
                draw_styles.get_default_hand_connections_style(),
            )
        return frame
