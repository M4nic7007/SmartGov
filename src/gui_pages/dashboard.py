# src/gui_pages/dashboard.py
from __future__ import annotations

import time
import cv2
import tkinter as tk
from tkinter import ttk

import numpy as np

try:
    from PIL import Image, ImageTk
except Exception as e:
    raise RuntimeError("Falta Pillow. Instala: pip install pillow") from e

from .base import BasePage


# -------------------- helpers --------------------
def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def score_to_color(score: float) -> str:
    """
    0 = mau (vermelho) -> 100 = bom (verde)
    """
    s = float(score)
    if s < 25:
        return "#c00000"  # vermelho escuro
    if s < 50:
        return "#ff6a00"  # laranja
    if s < 75:
        return "#ffd400"  # amarelo
    return "#00a651"      # verde


def bgr_to_photo(img_bgr, out_w: int, out_h: int):
    if img_bgr is None:
        return None
    if not isinstance(img_bgr, np.ndarray) or img_bgr.ndim != 3:
        return None
    resized = cv2.resize(img_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    return ImageTk.PhotoImage(image=pil)


def make_placeholder(out_w: int, out_h: int, title: str):
    img = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    cv2.putText(img, title, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(img, "Sem video", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2, cv2.LINE_AA)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    return ImageTk.PhotoImage(image=pil)


def label_012_to_text(lbl: int) -> str:
    if lbl == 0:
        return "NORMAL"
    if lbl == 1:
        return "RISCO"
    return "MÁ"


# -------------------- widgets --------------------
class CameraCard(ttk.Frame):
    """
    Card:
      - Título
      - Área de vídeo 16:9 com tamanho fixo (controlada por apply_card_sizes)
      - Texto de score
    """
    def __init__(self, master, title: str):
        super().__init__(master, padding=(14, 14), style="Card.TFrame")
        self.title = title

        self._img_ref = None
        self._video_w = 420
        self._video_h = int(self._video_w * 9 / 16)

        self.lbl_title = ttk.Label(self, text=title, style="CardTitle.TLabel")
        self.lbl_title.grid(row=0, column=0, sticky="w", pady=(0, 10))

        self.video_border = ttk.Frame(self, style="VideoBorder.TFrame")
        self.video_border.grid(row=1, column=0, sticky="w")
        self.video_border.grid_propagate(False)

        self.video = ttk.Label(self.video_border)
        self.video.place(x=0, y=0, relwidth=1.0, relheight=1.0)

        self.lbl_score = ttk.Label(self, text="Score: -", style="CardScore.TLabel")
        self.lbl_score.grid(row=2, column=0, sticky="w", pady=(10, 0))

        self.set_video_size(self._video_w, self._video_h)
        self.set_placeholder()

    def set_video_size(self, w: int, h: int):
        self._video_w = int(w)
        self._video_h = int(h)
        self.video_border.configure(width=self._video_w, height=self._video_h)

    def set_frame(self, frame_bgr):
        img = bgr_to_photo(frame_bgr, self._video_w, self._video_h)
        if img is None:
            self.set_placeholder()
            return
        self._img_ref = img
        self.video.configure(image=img)

    def set_placeholder(self):
        img = make_placeholder(self._video_w, self._video_h, self.title.upper())
        self._img_ref = img
        self.video.configure(image=img)

    def hide_video(self):
        self.video.configure(image="")
        self._img_ref = None

    def set_score(self, txt: str):
        self.lbl_score.configure(text=txt)


# -------------------- page --------------------
class DashboardPage(BasePage):
    def __init__(self, master):
        super().__init__(master, style="Main.TFrame")
        self._last_frames = {"face": None, "posture": None, "hands": None}
        self._last_tick_ts = 0.0

        # layout:
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=0)
        self.grid_rowconfigure(2, weight=1)
        self.grid_columnconfigure(0, weight=1)

        # ---------------- TOP BAR ----------------
        self.top = ttk.Frame(self, style="Main.TFrame")
        self.top.grid(row=0, column=0, sticky="ew", pady=(4, 18))
        self.top.grid_columnconfigure(0, weight=1)
        self.top.grid_columnconfigure(1, weight=0)

        self.status_box = ttk.Frame(self.top, style="Main.TFrame")
        self.status_box.grid(row=0, column=0, sticky="w")

        self.lbl_status = ttk.Label(self.status_box, text="Estado: INATIVA", style="Info.TLabel")
        self.lbl_status.grid(row=0, column=0, sticky="w")

        self.lbl_influx = ttk.Label(self.status_box, text="Influx: -", style="Info.TLabel")
        self.lbl_influx.grid(row=0, column=1, sticky="w", padx=(16, 0))

        self.lbl_last = ttk.Label(self.status_box, text="Atualização: -", style="Info.TLabel")
        self.lbl_last.grid(row=0, column=2, sticky="w", padx=(16, 0))

        self.lbl_cams = ttk.Label(self.status_box, text="Cams: -", style="Info.TLabel")
        self.lbl_cams.grid(row=0, column=3, sticky="w", padx=(16, 0))

        self.ctrl_box = ttk.Frame(self.top, style="Main.TFrame")
        self.ctrl_box.grid(row=0, column=1, sticky="e")

        self.btn_start = ttk.Button(self.ctrl_box, text="Iniciar", command=self._on_start, style="Primary.TButton")
        self.btn_stop = ttk.Button(self.ctrl_box, text="Parar", command=self._on_stop, style="Danger.TButton")
        self.btn_start.grid(row=0, column=0, padx=(0, 10))
        self.btn_stop.grid(row=0, column=1)

        # ---------------- CARDS ----------------
        self.cards = ttk.Frame(self, style="Main.TFrame")
        self.cards.grid(row=1, column=0, sticky="ew")
        for c in range(3):
            self.cards.grid_columnconfigure(c, weight=1)

        self.w_face = ttk.Frame(self.cards, style="Card.TFrame")
        self.w_post = ttk.Frame(self.cards, style="Card.TFrame")
        self.w_hands = ttk.Frame(self.cards, style="Card.TFrame")

        self.w_face.grid(row=0, column=0, sticky="n", padx=(0, 18))
        self.w_post.grid(row=0, column=1, sticky="n", padx=9)
        self.w_hands.grid(row=0, column=2, sticky="n", padx=(18, 0))

        self.card_face = CameraCard(self.w_face, "Cara")
        self.card_posture = CameraCard(self.w_post, "Postura")
        self.card_hands = CameraCard(self.w_hands, "Mãos")

        self.card_face.pack(anchor="n")
        self.card_posture.pack(anchor="n")
        self.card_hands.pack(anchor="n")

        # ---------------- BOTTOM: GENERAL SCORE BAR (só no Dashboard) ----------------
        self.bottom = ttk.Frame(self, style="Main.TFrame")
        self.bottom.grid(row=2, column=0, sticky="ew", pady=(18, 0))
        self.bottom.grid_columnconfigure(0, weight=1)  # barra expande
        self.bottom.grid_columnconfigure(1, weight=0)  # texto fixo

        # Canvas bar (permite cores)
        self._bar_w = 520
        self._bar_h = 18

        try:
            bg = str(self.cget("background"))
        except Exception:
            bg = "white"

        self.score_canvas = tk.Canvas(
            self.bottom,
            width=self._bar_w,
            height=self._bar_h,
            highlightthickness=0,
            bd=0,
            bg=bg,
        )
        self.score_canvas.grid(row=0, column=0, sticky="e", padx=(80, 14))

        self.lbl_score_big = ttk.Label(self.bottom, text="General Score: -", style="Title.TLabel")
        self.lbl_score_big.grid(row=0, column=1, sticky="w", padx=(0, 80))

        self._draw_general_bar(0.0)

    # -------- helper: apanhar a app root --------
    def _get_app(self):
        return self.winfo_toplevel()

    # ------------- start/stop (GUI principal) -------------
    def _on_start(self):
        app = self._get_app()
        if hasattr(app, "start_monitoring") and callable(getattr(app, "start_monitoring")):
            app.start_monitoring()
            return
        print("[Dashboard] App sem start_monitoring()")

    def _on_stop(self):
        app = self._get_app()
        if hasattr(app, "stop_monitoring") and callable(getattr(app, "stop_monitoring")):
            app.stop_monitoring()
            return
        print("[Dashboard] App sem stop_monitoring()")

    # ------------- sizing -------------
    def apply_card_sizes(self, main_w: int):
        if main_w <= 1:
            return
        usable = main_w - 24 * 2 - 60
        per = int(usable / 3)
        video_w = clamp(per - 70, 320, 520)
        video_h = int(video_w * 9 / 16)
        for card in (self.card_face, self.card_posture, self.card_hands):
            card.set_video_size(video_w, video_h)

    # ------------- general score bar -------------
    def _draw_general_bar(self, score: float):
        """
        0 = mau (vermelho) -> 100 = bom (verde)
        """
        s = float(score)
        frac = clamp01(s / 100.0)

        w = int(self._bar_w)
        h = int(self._bar_h)

        self.score_canvas.delete("all")

        # fundo
        self.score_canvas.create_rectangle(0, 0, w, h, fill="#d9d9d9", outline="#b0b0b0")

        # preenchimento
        fill_w = int(w * frac)
        if fill_w > 0:
            self.score_canvas.create_rectangle(0, 0, fill_w, h, fill=score_to_color(s), outline="")

        # marcas
        for x in (0.25, 0.50, 0.75):
            xx = int(w * x)
            self.score_canvas.create_line(xx, 0, xx, h, fill="#808080")

    # ------------- tick update -------------
    def on_tick(self, st, frames, show_video: bool):
        self._last_tick_ts = time.time()

        # Estado
        running = getattr(st, "is_running", None)
        if running is None:
            state_txt = getattr(st, "state_text", "INATIVA")
            running_bool = True
        else:
            running_bool = bool(running)
            state_txt = "ATIVA" if running_bool else "INATIVA"
        self.lbl_status.configure(text=f"Estado: {state_txt}")

        # Influx
        influx_on = getattr(st, "influx_on", None)
        if influx_on is None:
            self.lbl_influx.configure(text="Influx: -")
        else:
            self.lbl_influx.configure(text=f"Influx: {'ON' if influx_on else 'OFF'}")

        self.lbl_last.configure(text="Atualização: agora")

        # Cams ids
        try:
            app = self._get_app()
            cfg = getattr(getattr(app, "engine", None), "cfg", None)
            if cfg is None:
                raise RuntimeError("sem cfg")
            f = int(getattr(cfg, "cam_face_idx", 0))
            p = int(getattr(cfg, "cam_posture_idx", 1))
            h = int(getattr(cfg, "cam_hands_idx", 2))
            self.lbl_cams.configure(text=f"Cams: F={f} P={p} H={h}")
        except Exception:
            self.lbl_cams.configure(text="Cams: -")

        # Scores (cards)
        face_txt = "FADIGA" if st.face_label == 1 else ("OK" if st.face_label == 0 else "-")
        self.card_face.set_score(f"Cara={face_txt}")

        post_txt = label_012_to_text(st.posture_label) if st.posture_label >= 0 else "-"
        self.card_posture.set_score(f"Postura={post_txt}")

        hl = label_012_to_text(st.hand_left_label) if st.hand_left_label >= 0 else "-"
        hr = label_012_to_text(st.hand_right_label) if st.hand_right_label >= 0 else "-"
        p_h = max(float(getattr(st, "hand_left_p", 0.0)), float(getattr(st, "hand_right_p", 0.0)))
        self.card_hands.set_score(f"Mão Esquerda={hl} | Mão Direita={hr}")

        # Vídeo
        if show_video:
            if frames:
                for k in ("face", "posture", "hands"):
                    f0 = frames.get(k)
                    if isinstance(f0, np.ndarray) and f0.ndim == 3:
                        self._last_frames[k] = f0

            self.card_face.set_frame(self._last_frames.get("face"))
            self.card_posture.set_frame(self._last_frames.get("posture"))
            self.card_hands.set_frame(self._last_frames.get("hands"))
        else:
            self.card_face.hide_video()
            self.card_posture.hide_video()
            self.card_hands.hide_video()

        # General score (0=mau, 100=bom)
        gs = float(getattr(st, "general_score", 0.0))
        self._draw_general_bar(gs)
        self.lbl_score_big.configure(text=f"General Score: {gs:.1f}")

        # UX: botões conforme estado
        try:
            self.btn_start.configure(state=("disabled" if running_bool else "normal"))
            self.btn_stop.configure(state=("normal" if running_bool else "disabled"))
        except Exception:
            pass
