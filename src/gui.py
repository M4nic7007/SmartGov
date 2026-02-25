# src/gui.py
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from src.realtime_engine import EngineConfig, RealtimeEngine

from src.gui_pages.dashboard import DashboardPage
from src.gui_pages.settings import SettingsPage
from src.gui_pages.telemetry import TelemetryPage
from src.gui_pages.help import HelpPage


def _load_runtime_cfg(runtime_dir: Path) -> dict:
    """
    Lê runtime/gui_config.json (se existir). Se falhar, retorna {}.
    """
    p = runtime_dir / "gui_config.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


class SmartGovApp(tk.Tk):
    def __init__(self, engine: RealtimeEngine, no_cam: bool, gui_fps: float):
        super().__init__()
        self.engine = engine
        self.no_cam = bool(no_cam)
        self.gui_fps = float(gui_fps)

        # runtime dir para SettingsPage
        self.runtime_dir = Path("runtime")
        self.runtime_dir.mkdir(parents=True, exist_ok=True)

        self.title("SmartGov Dashboard")
        self.minsize(1100, 650)

        self.show_video = tk.BooleanVar(value=True)

        self._setup_style()
        self._build_layout()

        self._active_page_name = "Dashboard"
        self.show_page("Dashboard")

        # resize debounce (só interessa para dashboard)
        self.bind("<Configure>", self._on_resize)

        # loop GUI (com FPS fixo)
        self._tick_delay_ms = max(30, int(1000 / max(1.0, self.gui_fps)))
        self.after(self._tick_delay_ms, self._tick)

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------ Style ------------------
    def _setup_style(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure("Sidebar.TFrame", background="#2b2b2b")
        style.configure("Main.TFrame", background="#f4f4f4")
        style.configure("SidebarTitle.TLabel", background="#2b2b2b", foreground="white",
                        font=("Segoe UI", 22, "bold"))
        style.configure("SidebarLine.TFrame", background="#5a5a5a")

        style.configure("TopTitle.TLabel", background="#f4f4f4", foreground="black",
                        font=("Segoe UI", 22, "bold"))
        style.configure("TopScore.TLabel", background="#f4f4f4", foreground="black",
                        font=("Segoe UI", 14, "bold"))

        style.configure("Title.TLabel", background="#f4f4f4", foreground="black",
                        font=("Segoe UI", 18, "bold"))
        style.configure("Body.TLabel", background="#f4f4f4", foreground="black",
                        font=("Segoe UI", 11))
        style.configure("BodyBold.TLabel", background="#f4f4f4", foreground="black",
                        font=("Segoe UI", 11, "bold"))

        style.configure("Card.TFrame", background="white")
        style.configure("CardTitle.TLabel", background="white", foreground="black",
                        font=("Segoe UI", 13, "bold"))
        style.configure("CardScore.TLabel", background="white", foreground="black",
                        font=("Segoe UI", 11))
        style.configure("VideoBorder.TFrame", background="black")

        style.configure("Info.TLabel", background="#2b2b2b", foreground="#ffd400",
                        font=("Segoe UI", 10, "bold"))
        style.configure("Muted.TLabel", background="#f4f4f4", foreground="#666666",
                        font=("Segoe UI", 10))

        style.configure("Primary.TButton")
        style.configure("Danger.TButton")

    # ------------------ Layout ------------------
    def _build_layout(self):
        root = ttk.Frame(self, style="Main.TFrame")
        root.pack(fill="both", expand=True)

        # Sidebar
        self.sidebar = ttk.Frame(root, style="Sidebar.TFrame", width=240)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        # Main
        self.main = ttk.Frame(root, style="Main.TFrame")
        self.main.pack(side="left", fill="both", expand=True)

        self._build_sidebar()
        self._build_main()

        self.after(60, self._apply_dashboard_sizes)

    def _build_sidebar(self):
        top = ttk.Frame(self.sidebar, style="Sidebar.TFrame", padding=(16, 18))
        top.pack(fill="x")
        ttk.Label(top, text="SmartGov.HCA", style="SidebarTitle.TLabel").pack(anchor="w")

        ttk.Frame(self.sidebar, style="SidebarLine.TFrame", height=2).pack(fill="x", padx=16, pady=(10, 14))

        btns = ttk.Frame(self.sidebar, style="Sidebar.TFrame", padding=(16, 0))
        btns.pack(fill="x")

        def nav_btn(label, page):
            ttk.Button(btns, text=label, command=lambda: self.show_page(page)).pack(fill="x", pady=7)

        nav_btn("Dashboard", "Dashboard")
        nav_btn("Configurações", "Configurações")
        nav_btn("Telemetria", "Telemetria")
        nav_btn("Ajuda", "Ajuda")

        ttk.Frame(self.sidebar, style="SidebarLine.TFrame", height=2).pack(fill="x", padx=16, pady=(16, 12))

        ctr = ttk.Frame(self.sidebar, style="Sidebar.TFrame", padding=(16, 0))
        ctr.pack(fill="x")

        ttk.Checkbutton(
            ctr,
            text="Mostrar vídeo",
            variable=self.show_video,
        ).pack(anchor="w", pady=(0, 10))

        if self.no_cam:
            ttk.Label(ctr, text="Modo de teste (--no-cam)", style="Info.TLabel").pack(anchor="w", pady=(6, 0))

    def _build_main(self):
        # Topbar
        top = ttk.Frame(self.main, style="Main.TFrame", padding=(24, 18))
        top.pack(fill="x")
        self.lbl_title = ttk.Label(top, text="Dashboard", style="TopTitle.TLabel")
        self.lbl_title.pack(side="left")

        # Container de páginas
        self.page_host = ttk.Frame(self.main, style="Main.TFrame", padding=(24, 14))
        self.page_host.pack(fill="both", expand=True)

        self.pages = {
            "Dashboard": DashboardPage(self.page_host),
            "Configurações": SettingsPage(self.page_host),
            "Telemetria": TelemetryPage(self.page_host),
            "Ajuda": HelpPage(self.page_host),
        }

        for p in self.pages.values():
            p.pack_forget()

    # ------------------ Start/Stop (para o Dashboard) ------------------
    def start_monitoring(self):
        try:
            self.engine.start()
        except Exception as e:
            print(f"[GUI] erro ao iniciar: {e!r}", file=sys.stderr)

    def stop_monitoring(self):
        try:
            self.engine.stop()
        except Exception as e:
            print(f"[GUI] erro ao parar: {e!r}", file=sys.stderr)

    # ------------------ Settings callback ------------------
    def on_config_updated(self, cfg: dict):
        """
        Chamado pelo SettingsPage quando faz Guardar.
        Aplica câmaras + modelos + influx, recriando o engine (mais robusto).
        """
        try:
            was_running = bool(getattr(self.engine, "running", True))

            # parar e fechar o engine antigo
            try:
                self.engine.stop()
            except Exception:
                pass
            try:
                self.engine.close()
            except Exception:
                pass

            cams = cfg.get("cameras", {})
            models = cfg.get("models", {})
            influx = cfg.get("influx", {})

            old_cfg = getattr(self.engine, "cfg", None)

            new_cfg = EngineConfig(
                subject=getattr(old_cfg, "subject", "S01") if old_cfg else "S01",
                retry_seconds=getattr(old_cfg, "retry_seconds", 5) if old_cfg else 5,
                hz=float(getattr(old_cfg, "hz", 5.0) if old_cfg else 5.0),

                camera_face_tag=getattr(old_cfg, "camera_face_tag", "frontal") if old_cfg else "frontal",
                camera_posture_tag=getattr(old_cfg, "camera_posture_tag", "lateral") if old_cfg else "lateral",
                camera_hands_tag=getattr(old_cfg, "camera_hands_tag", "top") if old_cfg else "top",

                cam_face_idx=int(cams.get("face", getattr(old_cfg, "cam_face_idx", 0) if old_cfg else 0)),
                cam_posture_idx=int(cams.get("posture", getattr(old_cfg, "cam_posture_idx", 1) if old_cfg else 1)),
                cam_hands_idx=int(cams.get("hands", getattr(old_cfg, "cam_hands_idx", 2) if old_cfg else 2)),

                influx_url=str(influx.get("url", getattr(old_cfg, "influx_url", ""))) if old_cfg else str(influx.get("url", "")),
                influx_org=str(influx.get("org", getattr(old_cfg, "influx_org", ""))) if old_cfg else str(influx.get("org", "")),
                influx_bucket=str(influx.get("bucket", getattr(old_cfg, "influx_bucket", ""))) if old_cfg else str(influx.get("bucket", "")),
                influx_token=str(influx.get("token", getattr(old_cfg, "influx_token", ""))) if old_cfg else str(influx.get("token", "")),
            )

            # aplicar paths dos modelos
            def _p(v, fallback):
                v = str(v).strip() if v is not None else ""
                return Path(v) if v else fallback

            new_cfg.face_model_path = _p(models.get("face_model_path"), getattr(old_cfg, "face_model_path", None) if old_cfg else None)
            new_cfg.posture_model_path = _p(models.get("posture_model_path"), getattr(old_cfg, "posture_model_path", None) if old_cfg else None)
            new_cfg.hand_left_model_path = _p(models.get("hand_left_model_path"), getattr(old_cfg, "hand_left_model_path", None) if old_cfg else None)
            new_cfg.hand_right_model_path = _p(models.get("hand_right_model_path"), getattr(old_cfg, "hand_right_model_path", None) if old_cfg else None)

            # recriar engine (limpo e garante reload)
            self.engine = RealtimeEngine(new_cfg, dummy_mode=self.no_cam)

            if was_running:
                self.engine.start()
            else:
                self.engine.stop()

        except Exception as e:
            print(f"[GUI] erro ao aplicar config: {e!r}", file=sys.stderr)

    def open_runtime_folder(self):
        try:
            import subprocess
            subprocess.Popen(["explorer", str(self.runtime_dir.resolve())])
        except Exception as e:
            print(f"[GUI] não foi possível abrir runtime: {e!r}", file=sys.stderr)

    # ------------------ Pages ------------------
    def show_page(self, name: str):
        if name not in self.pages:
            return

        old = getattr(self, "_active_page_name", None)
        if old and old in self.pages:
            try:
                self.pages[old].on_hide()
            except Exception:
                pass
            self.pages[old].pack_forget()

        self._active_page_name = name
        self.lbl_title.configure(text=name)

        self.pages[name].pack(fill="both", expand=True)
        try:
            self.pages[name].on_show()
        except Exception:
            pass

        if name == "Dashboard":
            self.after(10, self._apply_dashboard_sizes)

    # ------------------ Resize / sizes ------------------
    def _apply_dashboard_sizes(self):
        if self._active_page_name != "Dashboard":
            return
        try:
            w = self.main.winfo_width()
            self.pages["Dashboard"].apply_card_sizes(w)
        except Exception:
            pass

    def _on_resize(self, _evt):
        if self._active_page_name == "Dashboard":
            self.after(50, self._apply_dashboard_sizes)

    # ------------------ Ticks ------------------
    def _tick(self):
        try:
            show = bool(self.show_video.get())

            # do_sleep=False para não bloquear o loop do Tk
            st, frames = self.engine.step(show_video=show, draw_overlays=True, do_sleep=False)

            page = self.pages.get(self._active_page_name)
            if page is not None:
                page.on_tick(st, frames, show)

        except Exception as e:
            print(f"[GUI] erro: {e!r}", file=sys.stderr)

        self.after(self._tick_delay_ms, self._tick)

    def _on_close(self):
        try:
            self.engine.close()
        except Exception:
            pass
        self.destroy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cam", action="store_true", help="Modo teste sem câmaras.")
    ap.add_argument("--fps", type=float, default=5.0, help="FPS do engine (cálculo/telemetria).")
    ap.add_argument("--gui-fps", type=float, default=25.0, help="FPS do loop da GUI.")
    ap.add_argument("--subject", type=str, default="S01")
    ap.add_argument("--retry-seconds", type=int, default=5)
    args = ap.parse_args()

    runtime_dir = Path("runtime")
    runtime_dir.mkdir(parents=True, exist_ok=True)

    # ✅ carrega config guardada ANTES de criar o engine
    rt_cfg = _load_runtime_cfg(runtime_dir)
    cams = rt_cfg.get("cameras", {})
    models = rt_cfg.get("models", {})
    influx = rt_cfg.get("influx", {})

    cfg = EngineConfig(
        subject=args.subject,
        retry_seconds=args.retry_seconds,
        hz=float(args.fps),

        cam_face_idx=int(cams.get("face", 0)),
        cam_posture_idx=int(cams.get("posture", 1)),
        cam_hands_idx=int(cams.get("hands", 2)),

        influx_url=str(influx.get("url", "")),
        influx_org=str(influx.get("org", "")),
        influx_bucket=str(influx.get("bucket", "")),
        influx_token=str(influx.get("token", "")),
    )

    def _p(v):
        v = str(v).strip() if v is not None else ""
        return Path(v) if v else None

    cfg.face_model_path = _p(models.get("face_model_path"))
    cfg.posture_model_path = _p(models.get("posture_model_path"))
    cfg.hand_left_model_path = _p(models.get("hand_left_model_path"))
    cfg.hand_right_model_path = _p(models.get("hand_right_model_path"))

    engine = RealtimeEngine(cfg, dummy_mode=args.no_cam)

    app = SmartGovApp(engine, no_cam=args.no_cam, gui_fps=args.gui_fps)
    app.mainloop()


if __name__ == "__main__":
    main()
