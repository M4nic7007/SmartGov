import mediapipe as mp
import cv2
import numpy as np
from dataclasses import dataclass

mp_hands = mp.solutions.hands
draw_utils = mp.solutions.drawing_utils
draw_styles = mp.solutions.drawing_styles


@dataclass
class HandMetrics:
    valid: bool
    wrist_ext_deg: float = 0.0
    ulnar_dev_deg: float = 0.0
    finger_spread: float = 0.0
    speed_px: float = 0.0


@dataclass
class HandObservation:
    handedness: str          # "Left" | "Right"
    landmarks: object        # mediapipe LandmarkList
    metrics: HandMetrics


class HandAnalyzer:
    def __init__(self, mirror: bool = False, auto_swap: bool = True,
                 min_det: float = 0.5, min_track: float = 0.5):
        """
        mirror=True  -> imagem de entrada está espelhada (ex.: Camo) e queremos compensar.
        auto_swap=True -> força Left/Right com base na posição x da mão na imagem.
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

        # histórico por mão p/ velocidade (centro da palma)
        self.prev = {
            "Left":  {"center": None, "t": None},
            "Right": {"center": None, "t": None},
        }

    # ---------- helpers geométricos ----------
    def _signed_angle_deg(self, v1, v2):
        """Ângulo assinado entre v1 e v2 em graus, intervalo [-180, 180]."""
        a1 = np.arctan2(v1[1], v1[0])
        a2 = np.arctan2(v2[1], v2[0])
        deg = np.degrees(a1 - a2)
        # normalizar para [-180, 180]
        while deg > 180.0:
            deg -= 360.0
        while deg < -180.0:
            deg += 360.0
        return float(deg)

    def _metrics_from_landmarks(self, pts, w):
        """
        Calcula:
        - wrist_ext_deg: +extensão / -flexão do punho
        - ulnar_dev_deg: desvio ulnar/radial dobrado p/ 0–90°
        - finger_spread: distância normalizada entre MCP do indicador e do mindinho
        """
        WRIST = 0
        INDEX_MCP = 5
        PINKY_MCP = 17
        MIDDLE_MCP = 9
        MIDDLE_TIP = 12

        wrist = pts[WRIST]
        idx   = pts[INDEX_MCP]
        pky   = pts[PINKY_MCP]
        mid   = pts[MIDDLE_MCP]
        tip   = pts[MIDDLE_TIP]

        palm_dir   = (idx - pky)          # eixo transversal da palma
        finger_dir = (tip - mid)          # direção dos dedos

        horiz    = np.array([1.0, 0.0])
        vertical = np.array([0.0, -1.0])

        # Desvio ulnar/radial em 0..180 (já não dobramos para 0..90)
        ulnar_signed = self._signed_angle_deg(palm_dir, horiz)  # [-180, 180]
        ulnar_dev = float(abs(ulnar_signed))                    # 0..180
        ulnar_dev = float(np.clip(ulnar_dev, 0.0, 180.0))


        # Extensão/flexão do punho (assinado)
        ext_signed = self._signed_angle_deg(finger_dir, vertical)   # 0 ≈ dedos para cima
        wrist_ext = float(np.clip(-ext_signed, -60.0, 60.0))        # +extensão / -flexão

        # Abertura da mão (normalizada ao width)
        finger_spread = float(np.linalg.norm(idx - pky) / (w + 1e-6))

        return wrist_ext, ulnar_dev, finger_spread

    # ---------- processamento principal ----------
    def process(self, frame):
        """Devolve lista de HandObservation (0, 1 ou 2 mãos)."""
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)

        if not res.multi_hand_landmarks:
            # reset centros
            for side in self.prev:
                self.prev[side]["center"] = None
                self.prev[side]["t"] = None
            return []

        observations = []
        import time

        for lm, cls in zip(res.multi_hand_landmarks, res.multi_handedness):
            # label original do MediaPipe ("Left"/"Right")
            side_raw = cls.classification[0].label

            # pontos 2D em píxeis
            pts = np.array([[p.x * w, p.y * h] for p in lm.landmark], dtype=np.float32)

            # decisão final de mão (auto_swap + mirror)
            wrist_x = pts[0][0]  # WRIST.x
            if self.auto_swap:
                if self.mirror:
                    # vídeo espelhado: a mão direita aparece à esquerda do ecrã
                    side = "Right" if wrist_x < w / 2 else "Left"
                else:
                    # vídeo normal: mão direita -> lado direito do ecrã
                    side = "Right" if wrist_x > w / 2 else "Left"
            else:
                side = side_raw

            # métricas geométricas
            wrist_ext, ulnar_dev, finger_spread = self._metrics_from_landmarks(pts, w)

            # velocidade do centro da palma por mão
            center = (pts[0] + pts[9]) / 2.0   # WRIST e MIDDLE_MCP
            t_now = time.time()
            speed = 0.0
            prev_c = self.prev[side]["center"]
            prev_t = self.prev[side]["t"]
            if prev_c is not None and prev_t is not None:
                dt = t_now - prev_t
                if dt > 0:
                    speed = float(np.linalg.norm(center - prev_c) / dt)

            # atualizar histórico dessa mão
            self.prev[side]["center"] = center
            self.prev[side]["t"] = t_now

            observations.append(
                HandObservation(
                    handedness=side,
                    landmarks=lm,
                    metrics=HandMetrics(
                        valid=True,
                        wrist_ext_deg=wrist_ext,
                        ulnar_dev_deg=ulnar_dev,
                        finger_spread=finger_spread,
                        speed_px=speed,
                    ),
                )
            )

        return observations

    # ---------- desenho ----------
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
