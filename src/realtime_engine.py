# src/realtime_engine.py
#
# Motor reutilizável: captura (3 cams) + inferência (face/posture/hands) + InfluxDB
# Usado por:
#   - src/gui.py (GUI)
#
# NOTA:
# - dummy_mode=True => não abre cams; gera frames dummy + scores simulados (para testar GUI)
# - show_video=False => não devolve frames (poupa CPU), mas calcula labels/score
# - do_sleep=False => não faz sleep interno (a GUI controla o ritmo)
#
# Start/Stop:
# - self.running controla execução real (pára mesmo e liberta câmaras)
# - start(): reativa e força tentativa de reabrir cams
# - stop(): desactiva, liberta cams, e deixa de escrever no Influx
#
# Regras:
# - fail-soft: se uma câmara falhar, continua com as outras
# - retry automático a cada retry_seconds
# - modelos: constrói features EXACTAMENTE como o modelo espera (se payload tiver "features")

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from collections import deque, defaultdict

import numpy as np
import cv2
from joblib import load

from src.config import (
    FRAME_WIDTH, FRAME_HEIGHT,
    EAR_THRESHOLD, WIN_PERCLOS, WIN_STATS,
    TH_SPEED_REST,
)

from src.fatigue_module import FatigueAnalyzer
from src.pose_module import PoseAnalyzer
from src.hand_module import HandAnalyzer
from src.posture.run_posture_model import posture_row_from_frame

from src.telemetry.influx_writer import (
    InfluxEnv,
    InfluxWriter,
    pick_fields,
    FACE_FIELDS, HAND_FIELDS, POSTURE_FIELDS
)


# ------------------ HELPERS ------------------
def safe_float(x, default=0.0) -> float:
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return float(default)
        return v
    except Exception:
        return float(default)


def map_face_pred(pred) -> int:
    p = int(pred)
    if p in (0, 1):
        return p
    if p in (1, 2):
        return 0 if p == 1 else 1
    return 1


def map_012_pred(pred) -> int:
    p = int(pred)
    # caso 0/1/2 correcto
    if p in (0, 1, 2):
        return p

    # caso 1/2 (alguns modelos “começam em 1”)
    if p in (1, 2):
        return 0 if p == 1 else 2

    return 2


def proba_class(clf, feats, target_class: int):
    if clf is None or (not hasattr(clf, "predict_proba")):
        return None
    try:
        probs = clf.predict_proba([feats])[0]
        classes = list(getattr(clf, "classes_", []))
        if classes and target_class in classes:
            return float(probs[classes.index(target_class)])
        return float(probs[-1])
    except Exception:
        return None


def load_model(path: Path, name: str):
    if path is None:
        raise RuntimeError(f"{name} path está None")
    if not path.exists():
        raise RuntimeError(f"{name} não encontrado em: {path}")
    obj = load(path)
    if isinstance(obj, dict) and "model" in obj:
        return obj["model"], obj.get("features")
    return obj, None


def build_feats(row: dict, feats_expected, feats_fallback, aliases=None, default: float = 0.0):
    use = list(feats_expected) if feats_expected else list(feats_fallback)
    aliases = aliases or {}

    out = []
    for feat in use:
        if feat in row:
            out.append(safe_float(row.get(feat), default))
            continue

        found = False
        for alt in aliases.get(feat, []):
            if alt in row:
                out.append(safe_float(row.get(alt), default))
                found = True
                break
        if found:
            continue

        out.append(float(default))
    return out


def label_012_to_text(lbl: int) -> str:
    if lbl == 0:
        return "NORMAL"
    if lbl == 1:
        return "RISCO"
    return "MÁ"


def label_012_to_bg(lbl: int):
    if lbl == 0:
        return (0, 160, 0)       # verde
    if lbl == 1:
        return (0, 255, 255)     # amarelo
    return (0, 0, 255)          # vermelho


def put_text(img, txt, org, scale=0.6, color=(255, 255, 255), bg=(0, 0, 0)):
    # ✅ fail-soft: se não for imagem válida, não desenha
    if img is None or (not isinstance(img, np.ndarray)) or img.ndim != 3:
        return img

    (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 2, y - h - 6), (x + w + 2, y + 4), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return img


# ------------------ HANDS STATE ------------------
class HandsState:
    def __init__(self, win_stats=1.0, win_rest=10.0, th_speed_rest=15.0):
        self.win_stats = float(win_stats)
        self.win_rest = float(win_rest)
        self.th_speed_rest = float(th_speed_rest)

        self.hist_ext = defaultdict(deque)
        self.hist_spd = defaultdict(deque)
        self.hist_rst = defaultdict(deque)

    def update(self, side: str, t: float, wrist_ext: float, speed: float):
        self.hist_ext[side].append((t, float(wrist_ext)))
        self.hist_spd[side].append((t, float(speed)))
        self.hist_rst[side].append((t, bool(speed < self.th_speed_rest)))

        keep = max(self.win_stats, self.win_rest)
        for dq in (self.hist_ext[side], self.hist_spd[side], self.hist_rst[side]):
            while dq and (t - dq[0][0]) > keep:
                dq.popleft()

        while self.hist_rst[side] and (t - self.hist_rst[side][0][0]) > self.win_rest:
            self.hist_rst[side].popleft()

    def mean_1s(self, side: str):
        t = self.hist_ext[side][-1][0] if self.hist_ext[side] else None
        if t is None:
            return 0.0, 0.0

        ext_vals = [v for tt, v in self.hist_ext[side] if (t - tt) <= self.win_stats]
        spd_vals = [v for tt, v in self.hist_spd[side] if (t - tt) <= self.win_stats]

        ext_mean = float(sum(ext_vals) / len(ext_vals)) if ext_vals else 0.0
        spd_mean = float(sum(spd_vals) / len(spd_vals)) if spd_vals else 0.0
        return ext_mean, spd_mean

    def rest_ratio(self, side: str):
        hist = self.hist_rst[side]
        if len(hist) < 2:
            return 0.0

        rest_time = 0.0
        pt, pr = hist[0]
        for tt, rr in list(hist)[1:]:
            dt = tt - pt
            if pr:
                rest_time += dt
            pt, pr = tt, rr

        span = hist[-1][0] - hist[0][0]
        if span <= 0:
            return 0.0
        return float(rest_time / span)


def hand_row(ts: int, side: str, obs, state: HandsState) -> dict:
    m = obs.metrics

    wrist_ext = safe_float(getattr(m, "wrist_ext_deg", getattr(m, "wrist_ext", 0.0)))
    ulnar_dev = safe_float(getattr(m, "ulnar_dev_deg", getattr(m, "ulnar_dev", 0.0)))
    finger_spread = safe_float(getattr(m, "finger_spread", 0.0))
    speed = safe_float(getattr(m, "speed_px", getattr(m, "speed", 0.0)))

    t = time.time()
    state.update(side, t, wrist_ext, speed)

    ext_mean_1s, speed_mean_1s = state.mean_1s(side)
    rest_ratio = state.rest_ratio(side)

    return {
        "ts": int(ts),
        "wrist_ext": wrist_ext,
        "ulnar_dev": ulnar_dev,
        "finger_spread": finger_spread,
        "speed": speed,
        "ext_mean_1s": safe_float(ext_mean_1s),
        "speed_mean_1s": safe_float(speed_mean_1s),
        "rest_ratio": safe_float(rest_ratio),
        "label": 0,
        # p_risk é opcional e só é preenchido após inferência
    }


# ------------------ CONFIG/STATUS ------------------
@dataclass
class EngineConfig:
    subject: str = "S01"

    # tags (Influx)
    camera_face_tag: str = "frontal"
    camera_posture_tag: str = "lateral"
    camera_hands_tag: str = "top"

    # índices (OpenCV)
    cam_face_idx: int = 0
    cam_posture_idx: int = 1
    cam_hands_idx: int = 2

    retry_seconds: int = 5
    hz: float = 5.0

    # modelos
    face_model_path: Path | None = None
    posture_model_path: Path | None = None
    hand_left_model_path: Path | None = None
    hand_right_model_path: Path | None = None

    # Influx vindo do GUI (se vazio, usa env)
    influx_url: str = ""
    influx_org: str = ""
    influx_bucket: str = ""
    influx_token: str = ""  # se vazio, usa env

    def ensure_paths(self):
        root = Path(__file__).resolve().parents[1]
        if self.face_model_path is None:
            self.face_model_path = root / "outputs" / "facial_modelV2.pkl"
        if self.posture_model_path is None:
            self.posture_model_path = root / "outputs" / "posture_modelV2.pkl"
        if self.hand_left_model_path is None:
            self.hand_left_model_path = root / "outputs" / "hand_left_modelV3.pkl"
        if self.hand_right_model_path is None:
            self.hand_right_model_path = root / "outputs" / "hand_right_modelV3.pkl"


@dataclass
class EngineStatus:
    ts: int = 0

    cams_face: bool = False
    cams_posture: bool = False
    cams_hands: bool = False

    face_label: int = -1
    face_p: float = 0.0

    posture_label: int = -1
    posture_p: float = 0.0

    hand_left_label: int = -1
    hand_left_p: float = 0.0
    hand_right_label: int = -1
    hand_right_p: float = 0.0

    general_score: float = 0.0

    # extras para GUI
    is_running: bool = True
    influx_on: bool = False
    state_text: str = "ATIVA"

    # para o Dashboard (tu já lês do engine.cfg, mas deixo também aqui)
    cam_face_idx: int = 0
    cam_posture_idx: int = 1
    cam_hands_idx: int = 2


def _sev012(lbl: int) -> float:
    if lbl == 0:
        return 0.0
    if lbl == 1:
        return 0.5
    if lbl == 2:
        return 1.0
    return 0.0


def compute_general_score(st: EngineStatus) -> float:

    # FACE (0/1)
    risk_face = 1.0 if st.face_label == 1 else 0.0

    # POSTURE (0/1/2)
    risk_posture = _sev012(st.posture_label)

    # HANDS (pior mão)
    risk_hands = max(
        _sev012(st.hand_left_label),
        _sev012(st.hand_right_label),
    )

    # pesos (documentáveis no relatório)
    w_face = 0.20
    w_post = 0.45
    w_hands = 0.35

    risk_total = (
        w_face * risk_face +
        w_post * risk_posture +
        w_hands * risk_hands
    )

    score = 100.0 * (1.0 - risk_total)
    return float(round(score, 1))



def _env_get(k: str) -> str:
    return str(os.environ.get(k, "")).strip()


def _resolve_influx_env(cfg: EngineConfig) -> InfluxEnv:
    """
    Merge:
      - usa UI se tiver valor
      - senão usa variáveis de ambiente
    Fail-soft:
      - se faltar algum campo essencial, levanta RuntimeError
    """
    url = (cfg.influx_url or _env_get("INFLUX_URL")).strip()
    org = (cfg.influx_org or _env_get("INFLUX_ORG")).strip()
    bucket = (cfg.influx_bucket or _env_get("INFLUX_BUCKET")).strip()
    token = (cfg.influx_token or _env_get("INFLUX_TOKEN")).strip()

    missing = [k for k, v in (("url", url), ("org", org), ("bucket", bucket), ("token", token)) if not v]
    if missing:
        raise RuntimeError(f"Influx incompleto (faltam: {', '.join(missing)})")

    return InfluxEnv(url=url, org=org, bucket=bucket, token=token)


# ------------------ ENGINE ------------------
class RealtimeEngine:
    def __init__(self, cfg: EngineConfig, dummy_mode: bool = False):
        cfg.ensure_paths()
        self.cfg = cfg
        self.dummy_mode = bool(dummy_mode)

        self.dt = 1.0 / float(cfg.hz)
        self.next_t = time.perf_counter()

        self.running = True

        # status
        self.status = EngineStatus()
        self.status.cam_face_idx = int(cfg.cam_face_idx)
        self.status.cam_posture_idx = int(cfg.cam_posture_idx)
        self.status.cam_hands_idx = int(cfg.cam_hands_idx)

        # ---------------- Influx (fail-soft) ----------------
        self.writer = None
        try:
            env = _resolve_influx_env(cfg)  # ✅ SEM mutações (evita FrozenInstanceError)
            self.writer = InfluxWriter(env, measurement="telemetry", batch_size=200, flush_interval_ms=1000)
        except Exception as e:
            print(f"[WARN] Influx desactivado (erro ao iniciar writer): {e!r}")
            self.writer = None
        self.status.influx_on = bool(self.writer)

        # ---------------- modelos (fail-soft) ----------------
        self.clf_face = self.clf_posture = self.clf_hl = self.clf_hr = None
        self.face_feats_expected = None
        self.posture_feats_expected = None
        self.hl_feats_expected = None
        self.hr_feats_expected = None

        try:
            self.clf_face, self.face_feats_expected = load_model(cfg.face_model_path, "Modelo facial")
        except Exception as e:
            print(f"[WARN] Sem modelo facial: {e!r}")

        try:
            self.clf_posture, self.posture_feats_expected = load_model(cfg.posture_model_path, "Modelo postura")
        except Exception as e:
            print(f"[WARN] Sem modelo postura: {e!r}")

        try:
            self.clf_hl, self.hl_feats_expected = load_model(cfg.hand_left_model_path, "Modelo mão esquerda")
        except Exception as e:
            print(f"[WARN] Sem modelo mão esquerda: {e!r}")

        try:
            self.clf_hr, self.hr_feats_expected = load_model(cfg.hand_right_model_path, "Modelo mão direita")
        except Exception as e:
            print(f"[WARN] Sem modelo mão direita: {e!r}")

        # fallbacks + aliases
        self.face_feats_fallback = ["ear_left", "ear_right", "ear_mean", "ear_mean_1s", "ear_std_1s", "perclos_3s"]
        self.face_aliases = {
            "p_fatigue": ["p_fatigue"],
            "ear_mean_1s": ["ear_mean_1s"],
            "ear_std_1s": ["ear_std_1s"],
        }

        self.posture_feats_fallback = ["trunk_deg", "shoulder_deg", "head_deg"]
        self.posture_aliases = {
            "trunk_deg": ["trunk_deg"],
            "shoulder_deg": ["shoulder_deg"],
            "head_deg": ["head_deg"],
        }

        self.hand_feats_fallback = ["wrist_ext", "ulnar_dev", "finger_spread", "speed", "ext_mean_1s", "speed_mean_1s", "rest_ratio"]
        self.hand_aliases = {
            "ext_mean_1s": ["ext_mean_1s", "ext_mean_"],
            "speed_mean_1s": ["speed_mean_1s"],
        }

        # ✅ NÃO imprimir warnings “modelo != runtime” quando o runtime já usa EXACTAMENTE feats_expected
        # (o warn antigo comparava com fallback e dava falso-positivo)
        self.face_feats_runtime = list(self.face_feats_expected) if self.face_feats_expected else list(self.face_feats_fallback)
        self.posture_feats_runtime = list(self.posture_feats_expected) if self.posture_feats_expected else list(self.posture_feats_fallback)
        self.hl_feats_runtime = list(self.hl_feats_expected) if self.hl_feats_expected else list(self.hand_feats_fallback)
        self.hr_feats_runtime = list(self.hr_feats_expected) if self.hr_feats_expected else list(self.hand_feats_fallback)

        # analisadores
        self.fatigue = FatigueAnalyzer(ear_thresh=EAR_THRESHOLD)
        self.pose_posture = PoseAnalyzer()
        self.hand = HandAnalyzer(mirror=True, auto_swap=True)
        self.hands_state = HandsState(win_stats=1.0, win_rest=10.0, th_speed_rest=TH_SPEED_REST)

        # face windows
        self.hist_ear = deque()
        self.hist_closed = deque()

        # tags modelos
        self.model_face = "face_modelV2"
        self.model_posture = "posture_modelV2"
        self.model_hand = "hand_modelV3"

        # cams
        self.cap_face = None
        self.cap_posture = None
        self.cap_hands = None
        self.last_try_face = 0.0
        self.last_try_posture = 0.0
        self.last_try_hands = 0.0

        self._dummy_t0 = time.time()

    # ------------------ start/stop ------------------
    def start(self):
        self.running = True
        self.status.is_running = True
        self.status.state_text = "ATIVA"
        self.last_try_face = 0.0
        self.last_try_posture = 0.0
        self.last_try_hands = 0.0

    def stop(self):
        self.running = False
        self.status.is_running = False
        self.status.state_text = "INATIVA"

        try:
            if self.cap_face is not None:
                self.cap_face.release()
        except Exception:
            pass
        self.cap_face = None

        try:
            if self.cap_posture is not None and self.cap_posture is not self.cap_face:
                self.cap_posture.release()
        except Exception:
            pass
        self.cap_posture = None

        try:
            if self.cap_hands is not None:
                self.cap_hands.release()
        except Exception:
            pass
        self.cap_hands = None

        self.status.cams_face = False
        self.status.cams_posture = False
        self.status.cams_hands = False

        self.status.face_label = -1
        self.status.posture_label = -1
        self.status.hand_left_label = -1
        self.status.hand_right_label = -1

        self.status.face_p = 0.0
        self.status.posture_p = 0.0
        self.status.hand_left_p = 0.0
        self.status.hand_right_p = 0.0

        self.status.general_score = 100.0
        # step() já garante que não escreve no Influx quando running=False

    # ------------------ cams ------------------
    def _try_open(self, name: str, idx: int):
        cap = cv2.VideoCapture(int(idx), cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            cap.release()
            return None
        print(f"[OK] Câmara '{name}' (idx={idx}) aberta.")
        return cap

    def _ensure_cams(self):
        if self.dummy_mode:
            self.status.cams_face = True
            self.status.cams_posture = True
            self.status.cams_hands = True
            return

        now = time.time()
        rs = max(1, int(self.cfg.retry_seconds))

        # FACE
        if self.cap_face is None and (now - self.last_try_face >= rs):
            self.last_try_face = now
            self.cap_face = self._try_open("face", self.cfg.cam_face_idx)
        self.status.cams_face = bool(self.cap_face)

        # POSTURE
        if int(self.cfg.cam_posture_idx) == int(self.cfg.cam_face_idx):
            self.cap_posture = self.cap_face
        else:
            if self.cap_posture is None and (now - self.last_try_posture >= rs):
                self.last_try_posture = now
                self.cap_posture = self._try_open("posture", self.cfg.cam_posture_idx)
        self.status.cams_posture = bool(self.cap_posture)

        # HANDS
        if self.cap_hands is None and (now - self.last_try_hands >= rs):
            self.last_try_hands = now
            self.cap_hands = self._try_open("hands", self.cfg.cam_hands_idx)
        self.status.cams_hands = bool(self.cap_hands)

    # ------------------ dummy ------------------
    def _dummy_frame(self, name: str):
        frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        put_text(frame, name.upper(), (40, 70), scale=1.4, bg=(0, 0, 0), color=(0, 255, 255))
        put_text(frame, "Modo de teste (--no-cam)", (40, 115), scale=0.8, bg=(0, 0, 0))
        t = time.time() - self._dummy_t0
        x = int((FRAME_WIDTH - 80) * (0.5 + 0.5 * math.sin(t)))
        cv2.rectangle(frame, (x, FRAME_HEIGHT - 120), (x + 80, FRAME_HEIGHT - 40), (0, 255, 255), -1)
        return frame

    # ------------------ close ------------------
    def close(self):
        try:
            if self.cap_face is not None:
                self.cap_face.release()
        except Exception:
            pass
        try:
            if self.cap_posture is not None and self.cap_posture is not self.cap_face:
                self.cap_posture.release()
        except Exception:
            pass
        try:
            if self.cap_hands is not None:
                self.cap_hands.release()
        except Exception:
            pass
        try:
            if self.writer is not None:
                self.writer.close()
        except Exception:
            pass

    # ------------------ step ------------------
    def step(self, show_video: bool = True, draw_overlays: bool = True, do_sleep: bool = True):
        ts = int(time.time())
        self.status.ts = ts
        self.status.influx_on = bool(self.writer)
        self.status.is_running = bool(self.running)
        self.status.state_text = "ATIVA" if self.running else "INATIVA"

        # manter IDs visíveis no Dashboard (e no status)
        self.status.cam_face_idx = int(self.cfg.cam_face_idx)
        self.status.cam_posture_idx = int(self.cfg.cam_posture_idx)
        self.status.cam_hands_idx = int(self.cfg.cam_hands_idx)

        frames_out = {"posture": None, "face": None, "hands": None}

        # parado => não abre cams, não processa, não escreve no influx
        if not self.running:
            self.status.cams_face = False
            self.status.cams_posture = False
            self.status.cams_hands = False
            self.status.general_score = 100.0
            if do_sleep:
                self._clock()
            return self.status, frames_out

        self._ensure_cams()

        # ---------------- DUMMY MODE ----------------
        if self.dummy_mode:
            t = time.time() - self._dummy_t0

            self.status.face_label = 1 if (int(t) // 3) % 2 else 0
            self.status.face_p = 0.85 if self.status.face_label == 1 else 0.15

            self.status.posture_label = (int(t) // 4) % 3
            self.status.posture_p = 0.2 if self.status.posture_label == 0 else (0.55 if self.status.posture_label == 1 else 0.85)

            self.status.hand_left_label = (int(t) // 5) % 3
            self.status.hand_right_label = (int(t + 2) // 5) % 3
            self.status.hand_left_p = 0.2 if self.status.hand_left_label == 0 else (0.55 if self.status.hand_left_label == 1 else 0.85)
            self.status.hand_right_p = 0.2 if self.status.hand_right_label == 0 else (0.55 if self.status.hand_right_label == 1 else 0.85)

            if show_video:
                frames_out["face"] = self._dummy_frame("face")
                frames_out["posture"] = self._dummy_frame("posture")
                frames_out["hands"] = self._dummy_frame("hands")

            self.status.general_score = compute_general_score(self.status)

            if do_sleep:
                self._clock()
            return self.status, frames_out

        # ---------------- NORMAL MODE ----------------

        # ================== FACE ==================
        if self.cap_face is not None:
            ok, frame_face = self.cap_face.read()
            if (not ok) or frame_face is None:
                try:
                    self.cap_face.release()
                except Exception:
                    pass
                self.cap_face = None
                self.status.cams_face = False
            else:
                now = time.time()
                face_lm, m_f = self.fatigue.process(frame_face)

                if m_f is not None and self.clf_face is not None:
                    ear_left = safe_float(getattr(m_f, "ear_left", 0.0))
                    ear_right = safe_float(getattr(m_f, "ear_right", 0.0))
                    ear_mean = 0.5 * (ear_left + ear_right)
                    eye_closed = bool(getattr(m_f, "eye_closed", False))

                    self.hist_ear.append((now, ear_mean))
                    self.hist_closed.append((now, eye_closed))

                    while self.hist_ear and (now - self.hist_ear[0][0]) > WIN_PERCLOS:
                        self.hist_ear.popleft()
                    while self.hist_closed and (now - self.hist_closed[0][0]) > WIN_PERCLOS:
                        self.hist_closed.popleft()

                    vals_1s = [v for t0, v in self.hist_ear if (now - t0) <= WIN_STATS]
                    if len(vals_1s) >= 2:
                        mean_1s = sum(vals_1s) / len(vals_1s)
                        std_1s = (sum((x - mean_1s) ** 2 for x in vals_1s) / (len(vals_1s) - 1)) ** 0.5
                    else:
                        mean_1s, std_1s = ear_mean, 0.0

                    perclos = 0.0
                    if len(self.hist_closed) >= 2:
                        closed = 0.0
                        pt, pc = self.hist_closed[0]
                        for tt, cc in list(self.hist_closed)[1:]:
                            dt0 = tt - pt
                            if pc:
                                closed += dt0
                            pt, pc = tt, cc
                        span = self.hist_closed[-1][0] - self.hist_closed[0][0]
                        if span > 0:
                            perclos = closed / span

                    row_face = {
                        "ts": ts,
                        "ear_left": ear_left,
                        "ear_right": ear_right,
                        "ear_mean": safe_float(ear_mean),
                        "ear_mean_1s": safe_float(mean_1s),
                        "ear_std_1s": safe_float(std_1s),
                        "perclos_3s": safe_float(perclos),
                        "label": 0,
                    }

                    feats_face = build_feats(
                        row_face,
                        self.face_feats_expected,
                        self.face_feats_fallback,
                        aliases=self.face_aliases,
                        default=0.0,
                    )

                    pred = self.clf_face.predict([feats_face])[0]
                    fatigue_pred = map_face_pred(pred)

                    p_fatigue = proba_class(self.clf_face, feats_face, 1)
                    p_fatigue = float(p_fatigue) if p_fatigue is not None else 0.0

                    row_face["label"] = int(fatigue_pred)
                    row_face["p_fatigue"] = float(p_fatigue)

                    self.status.face_label = int(fatigue_pred)
                    self.status.face_p = float(p_fatigue)

                    if self.writer is not None:
                        self.writer.write_point(
                            module="face",
                            subject=self.cfg.subject,
                            camera=self.cfg.camera_face_tag,
                            model=self.model_face,
                            fields=pick_fields(row_face, FACE_FIELDS),
                            ts=ts,
                        )

                    if show_video:
                        vis = frame_face.copy()
                        if draw_overlays:
                            try:
                                if face_lm is not None:
                                    out = self.fatigue.draw(vis, face_lm)
                                    if isinstance(out, np.ndarray):
                                        vis = out
                            except Exception:
                                pass
                        txt = "FADIGA" if fatigue_pred == 1 else "OK"
                        bg = (0, 0, 255) if fatigue_pred == 1 else (0, 160, 0)
                        put_text(vis, f"FACE: {txt}  p={p_fatigue:.2f}", (10, 30), bg=bg)
                        frames_out["face"] = vis

        # ================== POSTURE ==================
        if self.cap_posture is not None:
            ok, frame_posture = self.cap_posture.read()
            if (not ok) or frame_posture is None:
                if self.cap_posture is not self.cap_face:
                    try:
                        self.cap_posture.release()
                    except Exception:
                        pass
                self.cap_posture = None
                self.status.cams_posture = False
            else:
                if self.clf_posture is not None:
                    row_posture, vis_post = posture_row_from_frame(
                        frame_posture, self.pose_posture, self.clf_posture, ts
                    )
                else:
                    row_posture, vis_post = None, frame_posture

                if row_posture is not None and self.clf_posture is not None:
                    lbl = map_012_pred(row_posture.get("label", 0))
                    row_posture["label"] = int(lbl)

                    feats_p = build_feats(
                        row_posture,
                        self.posture_feats_expected,
                        self.posture_feats_fallback,
                        aliases=self.posture_aliases,
                        default=0.0,
                    )
                    p_bad = proba_class(self.clf_posture, feats_p, 2)
                    p_bad = float(p_bad) if p_bad is not None else 0.0
                    row_posture["p_bad_posture"] = float(p_bad)

                    self.status.posture_label = int(lbl)
                    self.status.posture_p = float(p_bad)

                    if self.writer is not None:
                        self.writer.write_point(
                            module="posture",
                            subject=self.cfg.subject,
                            camera=self.cfg.camera_posture_tag,
                            model=self.model_posture,
                            fields=pick_fields(row_posture, POSTURE_FIELDS),
                            ts=ts,
                        )

                    if show_video:
                        vis = vis_post if isinstance(vis_post, np.ndarray) else frame_posture.copy()
                        bg = label_012_to_bg(lbl)
                        put_text(vis, f"POSTURA: {label_012_to_text(lbl)}  p={p_bad:.2f}", (10, 30), bg=bg)
                        frames_out["posture"] = vis

        # ================== HANDS ==================
        if self.cap_hands is not None:
            ok, frame_hands = self.cap_hands.read()
            if (not ok) or frame_hands is None:
                try:
                    self.cap_hands.release()
                except Exception:
                    pass
                self.cap_hands = None
                self.status.cams_hands = False
            else:
                obs_list = self.hand.process(frame_hands)

                by_side = {}
                for o in obs_list:
                    if o.handedness not in by_side:
                        by_side[o.handedness] = o

                left_lbl = left_p = None
                right_lbl = right_p = None

                # LEFT
                if "Left" in by_side and self.clf_hl is not None:
                    row = hand_row(ts, "Left", by_side["Left"], self.hands_state)
                    feats = build_feats(
                        row,
                        self.hl_feats_expected,
                        self.hand_feats_fallback,
                        aliases=self.hand_aliases,
                        default=0.0,
                    )
                    pred = self.clf_hl.predict([feats])[0]
                    left_lbl = map_012_pred(pred)

                    # p_risk = prob da classe "má" (2)
                    left_p_ = proba_class(self.clf_hl, feats, 2)
                    left_p = float(left_p_) if left_p_ is not None else 0.0

                    row["label"] = int(left_lbl)
                    row["p_risk"] = float(left_p)  # ✅ nome certo para HAND_FIELDS

                    self.status.hand_left_label = int(left_lbl)
                    self.status.hand_left_p = float(left_p)

                    if self.writer is not None:
                        self.writer.write_point(
                            module="hand_left",
                            subject=self.cfg.subject,
                            camera=self.cfg.camera_hands_tag,
                            model=self.model_hand,
                            fields=pick_fields(row, HAND_FIELDS),
                            ts=ts,
                        )

                # RIGHT
                if "Right" in by_side and self.clf_hr is not None:
                    row = hand_row(ts, "Right", by_side["Right"], self.hands_state)
                    feats = build_feats(
                        row,
                        self.hr_feats_expected,
                        self.hand_feats_fallback,
                        aliases=self.hand_aliases,
                        default=0.0,
                    )
                    pred = self.clf_hr.predict([feats])[0]
                    right_lbl = map_012_pred(pred)

                    right_p_ = proba_class(self.clf_hr, feats, 2)
                    right_p = float(right_p_) if right_p_ is not None else 0.0

                    row["label"] = int(right_lbl)
                    row["p_risk"] = float(right_p)  # ✅ nome certo para HAND_FIELDS

                    self.status.hand_right_label = int(right_lbl)
                    self.status.hand_right_p = float(right_p)

                    if self.writer is not None:
                        self.writer.write_point(
                            module="hand_right",
                            subject=self.cfg.subject,
                            camera=self.cfg.camera_hands_tag,
                            model=self.model_hand,
                            fields=pick_fields(row, HAND_FIELDS),
                            ts=ts,
                        )

                if show_video:
                    vis = frame_hands.copy()
                    if draw_overlays:
                        try:
                            out = self.hand.draw(vis, obs_list)
                            if isinstance(out, np.ndarray):
                                vis = out
                        except Exception:
                            pass

                    if left_lbl is not None:
                        put_text(
                            vis,
                            f"L: {label_012_to_text(int(left_lbl))}  p={float(left_p or 0.0):.2f}",
                            (10, 30),
                            bg=label_012_to_bg(int(left_lbl)),
                        )
                    if right_lbl is not None:
                        put_text(
                            vis,
                            f"R: {label_012_to_text(int(right_lbl))}  p={float(right_p or 0.0):.2f}",
                            (10, 60),
                            bg=label_012_to_bg(int(right_lbl)),
                        )
                    frames_out["hands"] = vis

        # GENERAL SCORE
        self.status.general_score = compute_general_score(self.status)

        if do_sleep:
            self._clock()
        return self.status, frames_out

    def _clock(self):
        self.next_t += self.dt
        sleep_s = self.next_t - time.perf_counter()
        if sleep_s > 0:
            time.sleep(sleep_s)
        else:
            self.next_t = time.perf_counter()
