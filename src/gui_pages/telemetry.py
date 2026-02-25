# src/gui_pages/telemetry.py
from __future__ import annotations

import time
import webbrowser
from tkinter import ttk

from .base import BasePage


def _label_face(lbl: int) -> str:
    if lbl == 0:
        return "OK"
    if lbl == 1:
        return "FADIGA"
    return "-"


def _label_012(lbl: int) -> str:
    if lbl == 0:
        return "NORMAL"
    if lbl == 1:
        return "RISCO"
    if lbl == 2:
        return "MÁ"
    return "-"


def _fmt_age(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    if seconds < 0:
        return "-"
    if seconds < 1.0:
        return "agora"
    if seconds < 60:
        return f"{seconds:.0f}s"
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m}m {s:02d}s"


class TelemetryPage(BasePage):
    """
    Telemetria leve (sem queries ao Influx):
      - usa apenas o "st" vindo do engine.step()
      - contadores por sessão + últimos valores
    """

    def __init__(self, master):
        super().__init__(master, style="Main.TFrame", padding=(12, 12))

        self._t0 = time.time()
        self._last_tick_ts = None

        # contadores por sessão (estimados)
        self._count_face = 0
        self._count_posture = 0
        self._count_hands_l = 0
        self._count_hands_r = 0

        # timestamps da última “escrita” (estimada)
        self._last_write_face = None
        self._last_write_posture = None
        self._last_write_hands_l = None
        self._last_write_hands_r = None

        # ---------- UI ----------

        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)

        # Top status row (2 cards)
        self.card_status = self._make_card("Estado", row=1, col=0)
        self.card_counts = self._make_card("Sessão", row=1, col=1)

        # Bottom row (3 cards)
        self.card_face = self._make_card("Face", row=2, col=0)
        self.card_post = self._make_card("Posture", row=2, col=1)
        self.card_hands = self._make_card("Hands", row=3, col=0, col_span=2)

        # Status fields
        self.lbl_engine = ttk.Label(self.card_status, text="Engine: -", style="BodyBold.TLabel")
        self.lbl_influx = ttk.Label(self.card_status, text="Influx: -", style="BodyBold.TLabel")
        self.lbl_cams = ttk.Label(self.card_status, text="Câmaras: -", style="Body.TLabel")
        self.lbl_last = ttk.Label(self.card_status, text="Última atualização: -", style="Body.TLabel")

        self.lbl_engine.grid(row=0, column=0, sticky="w", pady=2)
        self.lbl_influx.grid(row=1, column=0, sticky="w", pady=2)
        self.lbl_cams.grid(row=2, column=0, sticky="w", pady=2)
        self.lbl_last.grid(row=3, column=0, sticky="w", pady=2)

        # ✅ Botão "Abrir Influx" (abre no browser)
        self.btn_open_influx = ttk.Button(
            self.card_status,
            text="Abrir Influx",
            command=self._open_influx,
            style="Primary.TButton",
        )
        self.btn_open_influx.grid(row=4, column=0, sticky="w", pady=(10, 0))

        # Counts fields
        self.lbl_uptime = ttk.Label(self.card_counts, text="Uptime: -", style="Body.TLabel")
        self.lbl_counts = ttk.Label(self.card_counts, text="Pontos (sessão): -", style="Body.TLabel", justify="left")
        self.lbl_uptime.grid(row=0, column=0, sticky="w", pady=2)
        self.lbl_counts.grid(row=1, column=0, sticky="w", pady=2)

        # Face fields
        self.lbl_face_last = ttk.Label(self.card_face, text="Última escrita: -", style="Body.TLabel")
        self.lbl_face_val = ttk.Label(self.card_face, text="Valor: -", style="BodyBold.TLabel")
        self.lbl_face_last.grid(row=0, column=0, sticky="w", pady=2)
        self.lbl_face_val.grid(row=1, column=0, sticky="w", pady=2)

        # Posture fields
        self.lbl_post_last = ttk.Label(self.card_post, text="Última escrita: -", style="Body.TLabel")
        self.lbl_post_val = ttk.Label(self.card_post, text="Valor: -", style="BodyBold.TLabel")
        self.lbl_post_last.grid(row=0, column=0, sticky="w", pady=2)
        self.lbl_post_val.grid(row=1, column=0, sticky="w", pady=2)

        # Hands fields
        self.lbl_h_last = ttk.Label(self.card_hands, text="Última escrita: -", style="Body.TLabel")
        self.lbl_h_val = ttk.Label(self.card_hands, text="Valor: -", style="BodyBold.TLabel", justify="left")
        self.lbl_h_last.grid(row=0, column=0, sticky="w", pady=2)
        self.lbl_h_val.grid(row=1, column=0, sticky="w", pady=2)

        # init text
        self._refresh_static()

    def _open_influx(self):
        """
        Abre a UI do InfluxDB no browser.
        Usa os valores do cfg do engine se existirem; caso contrário, fallback para localhost.
        """
        try:
            app = self.winfo_toplevel()
            eng = getattr(app, "engine", None)
            cfg = getattr(eng, "cfg", None) if eng is not None else None
            url = (getattr(cfg, "influx_url", "") or "").strip() if cfg is not None else ""
            if not url:
                url = "http://localhost:8086"
            webbrowser.open(url)
        except Exception:
            # fail-soft
            webbrowser.open("http://localhost:8086")

    def _make_card(self, title: str, row: int, col: int, col_span: int = 1):
        card = ttk.Frame(self, style="Card.TFrame", padding=(14, 14))
        card.grid(row=row, column=col, columnspan=col_span, sticky="nsew", padx=10, pady=10)
        card.grid_columnconfigure(0, weight=1)
        ttk.Label(card, text=title, style="CardTitle.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 10))
        inner = ttk.Frame(card, style="Card.TFrame")
        inner.grid(row=1, column=0, sticky="nsew")
        inner.grid_columnconfigure(0, weight=1)
        return inner

    def _refresh_static(self):
        self.lbl_uptime.configure(text="Uptime: 0s")
        self.lbl_counts.configure(text="Pontos (sessão): face=0 | posture=0 | handsL=0 | handsR=0")

    def on_show(self):
        # reset leve por sessão quando entras na página (opcional)
        self._t0 = time.time()
        self._last_tick_ts = None

        self._count_face = 0
        self._count_posture = 0
        self._count_hands_l = 0
        self._count_hands_r = 0

        self._last_write_face = None
        self._last_write_posture = None
        self._last_write_hands_l = None
        self._last_write_hands_r = None

        self._refresh_static()

    def on_tick(self, st, frames, show_video: bool):
        now = time.time()
        self._last_tick_ts = now

        # running / influx
        running = getattr(st, "is_running", getattr(st, "running", True))
        running_bool = bool(running)

        influx_on = getattr(st, "influx_on", None)
        influx_txt = "-" if influx_on is None else ("ON" if influx_on else "OFF")

        self.lbl_engine.configure(text=f"Engine: {'ATIVA' if running_bool else 'INATIVA'}")
        self.lbl_influx.configure(text=f"Influx: {influx_txt}")

        cams_face = bool(getattr(st, "cams_face", False))
        cams_post = bool(getattr(st, "cams_posture", False))
        cams_hands = bool(getattr(st, "cams_hands", False))
        self.lbl_cams.configure(
            text=f"Câmaras: face={'OK' if cams_face else 'OFF'} | posture={'OK' if cams_post else 'OFF'} | hands={'OK' if cams_hands else 'OFF'}"
        )
        self.lbl_last.configure(text="Última atualização: agora")

        # uptime + counts
        uptime = now - self._t0
        self.lbl_uptime.configure(text=f"Uptime: {_fmt_age(uptime)}")
        self.lbl_counts.configure(
            text=f"Pontos (sessão): face={self._count_face} | posture={self._count_posture} | handsL={self._count_hands_l} | handsR={self._count_hands_r}"
        )

        # só “conta” e “marca last_write” quando está a correr e Influx está ON
        can_write = running_bool and (influx_on is True)

        # Face
        face_lbl = int(getattr(st, "face_label", -1))
        face_p = float(getattr(st, "face_p", 0.0))
        self.lbl_face_val.configure(text=f"Valor: {_label_face(face_lbl)} (p={face_p:.2f})")

        if can_write and face_lbl in (0, 1):
            self._count_face += 1
            self._last_write_face = now

        self.lbl_face_last.configure(
            text=f"Última escrita: {_fmt_age(None if self._last_write_face is None else (now - self._last_write_face))}"
        )

        # Posture
        post_lbl = int(getattr(st, "posture_label", -1))
        post_p = float(getattr(st, "posture_p", 0.0))
        self.lbl_post_val.configure(text=f"Valor: {_label_012(post_lbl)} (p={post_p:.2f})")

        if can_write and post_lbl in (0, 1, 2):
            self._count_posture += 1
            self._last_write_posture = now

        self.lbl_post_last.configure(
            text=f"Última escrita: {_fmt_age(None if self._last_write_posture is None else (now - self._last_write_posture))}"
        )

        # Hands
        hl = int(getattr(st, "hand_left_label", -1))
        hr = int(getattr(st, "hand_right_label", -1))
        hl_p = float(getattr(st, "hand_left_p", 0.0))
        hr_p = float(getattr(st, "hand_right_p", 0.0))
        self.lbl_h_val.configure(
            text=f"Valor:\n  L={_label_012(hl)} (p={hl_p:.2f})\n  R={_label_012(hr)} (p={hr_p:.2f})"
        )

        if can_write and hl in (0, 1, 2):
            self._count_hands_l += 1
            self._last_write_hands_l = now
        if can_write and hr in (0, 1, 2):
            self._count_hands_r += 1
            self._last_write_hands_r = now

        # “última escrita hands” = max das duas
        last_h = None
        if self._last_write_hands_l is not None:
            last_h = self._last_write_hands_l
        if self._last_write_hands_r is not None:
            last_h = max(last_h, self._last_write_hands_r) if last_h is not None else self._last_write_hands_r

        self.lbl_h_last.configure(text=f"Última escrita: {_fmt_age(None if last_h is None else (now - last_h))}")
