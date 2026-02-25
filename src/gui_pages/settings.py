# src/gui_pages/settings.py
from __future__ import annotations

import json
from pathlib import Path
from tkinter import messagebox
from tkinter import ttk

from .base import BasePage


DEFAULT_CFG = {
    "cameras": {"face": 0, "posture": 1, "hands": 2},
    "models": {
        "face_model_path": "outputs/facial_model.pkl",
        "hand_left_model_path": "outputs/hand_left_model.pkl",
        "hand_right_model_path": "outputs/hand_right_model.pkl",
        "posture_model_path": "outputs/posture_model.pkl",
    },
    "influx": {
        "url": "http://localhost:8086",
        "org": "ipvc",
        "bucket": "smartgov",
        "token": "",
    },
}


def _as_int(s: str, fallback: int) -> int:
    try:
        return int(str(s).strip())
    except Exception:
        return fallback


class SettingsPage(BasePage):
    def __init__(self, master):
        super().__init__(master, style="Main.TFrame")

        self.cfg_path = self._resolve_cfg_path()
        self._cfg = {}

        # layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=1)

        # header
        hdr = ttk.Frame(self, style="Main.TFrame")
        hdr.grid(row=0, column=0, sticky="ew", pady=(4, 14))
        hdr.grid_columnconfigure(0, weight=1)


        btns = ttk.Frame(hdr, style="Main.TFrame")
        btns.grid(row=0, column=1, sticky="e")

        ttk.Button(btns, text="Recarregar", command=self.load_cfg).grid(row=0, column=0, padx=(0, 10))
        ttk.Button(btns, text="Guardar", command=self.save_cfg, style="Primary.TButton").grid(row=0, column=1, padx=(0, 10))
        ttk.Button(btns, text="Abrir runtime", command=self._open_runtime).grid(row=0, column=2)

        # body container
        body = ttk.Frame(self, style="Main.TFrame")
        body.grid(row=1, column=0, sticky="nsew")
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=1)

        # cards
        self.card_cam = self._make_card(body, "Câmaras", row=0, col=0)
        self.card_models = self._make_card(body, "Modelos", row=1, col=0)
        self.card_influx = self._make_card(body, "Influx", row=0, col=1)

        # fields (cameras)
        self.ent_cam_face = ttk.Entry(self.card_cam, width=14)
        self.ent_cam_post = ttk.Entry(self.card_cam, width=14)
        self.ent_cam_hands = ttk.Entry(self.card_cam, width=14)

        self._grid_labeled(self.card_cam, "Face", self.ent_cam_face, 0)
        self._grid_labeled(self.card_cam, "Posture", self.ent_cam_post, 1)
        self._grid_labeled(self.card_cam, "Hands", self.ent_cam_hands, 2)

        # fields (models)
        self.ent_face_model = ttk.Entry(self.card_models)
        self.ent_hand_l = ttk.Entry(self.card_models)
        self.ent_hand_r = ttk.Entry(self.card_models)
        self.ent_post_model = ttk.Entry(self.card_models)

        self._grid_labeled(self.card_models, "Face", self.ent_face_model, 0, wide=True)
        self._grid_labeled(self.card_models, "Hand Left", self.ent_hand_l, 1, wide=True)
        self._grid_labeled(self.card_models, "Hand Right", self.ent_hand_r, 2, wide=True)
        self._grid_labeled(self.card_models, "Posture", self.ent_post_model, 3, wide=True)

        # fields (influx)
        self.ent_influx_url = ttk.Entry(self.card_influx)
        self.ent_influx_org = ttk.Entry(self.card_influx)
        self.ent_influx_bucket = ttk.Entry(self.card_influx)
        self.ent_influx_token = ttk.Entry(self.card_influx, show="•")  # esconder token

        self._grid_labeled(self.card_influx, "URL", self.ent_influx_url, 0, wide=True)
        self._grid_labeled(self.card_influx, "ORG", self.ent_influx_org, 1, wide=True)
        self._grid_labeled(self.card_influx, "Bucket", self.ent_influx_bucket, 2, wide=True)
        self._grid_labeled(self.card_influx, "Token", self.ent_influx_token, 3, wide=True)

        # footer info
        self.lbl_path = ttk.Label(self, text=f"CFG: {self.cfg_path}", style="Muted.TLabel")
        self.lbl_path.grid(row=2, column=0, sticky="w", pady=(10, 0))

        self.load_cfg()

    # ---------- helpers UI ----------
    def _make_card(self, parent, title: str, row: int, col: int):
        card = ttk.Frame(parent, style="Card.TFrame", padding=(14, 14))
        card.grid(row=row, column=col, sticky="nsew", padx=(0, 18) if col == 0 else (18, 0), pady=(0, 18))
        card.grid_columnconfigure(1, weight=1)
        ttk.Label(card, text=title, style="CardTitle.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))
        return card

    def _grid_labeled(self, card, label: str, entry: ttk.Entry, r: int, wide: bool = False):
        ttk.Label(card, text=label, style="Info.TLabel").grid(row=r + 1, column=0, sticky="w", pady=6, padx=(0, 10))
        entry.grid(row=r + 1, column=1, sticky="ew" if wide else "w", pady=6)

    def _resolve_cfg_path(self) -> Path:
        # o toplevel (SmartGovApp) tem runtime_dir
        app = self.winfo_toplevel()
        rt = getattr(app, "runtime_dir", None)
        if rt:
            return Path(rt) / "gui_config.json"
        return Path("runtime") / "gui_config.json"

    def _set_entry(self, entry: ttk.Entry, value):
        entry.delete(0, "end")
        entry.insert(0, str(value))

    # ---------- load/save ----------
    def load_cfg(self):
        path = self.cfg_path
        path.parent.mkdir(parents=True, exist_ok=True)

        if not path.exists():
            self._cfg = json.loads(json.dumps(DEFAULT_CFG))
            self._write_cfg(self._cfg)
        else:
            try:
                self._cfg = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                self._cfg = json.loads(json.dumps(DEFAULT_CFG))
                self._write_cfg(self._cfg)

        self._populate_fields(self._cfg)
        self.lbl_path.configure(text=f"CFG: {self.cfg_path}")

    def save_cfg(self):
        cfg = self._read_fields()
        self._write_cfg(cfg)
        self._cfg = cfg
        messagebox.showinfo("Configurações", "Configurações guardadas com sucesso.")

        # ✅ APLICAR NO ENGINE: chamar o SmartGovApp (toplevel), não o page_host
        app = self.winfo_toplevel()
        cb = getattr(app, "on_config_updated", None)
        if callable(cb):
            cb(cfg)

    def _populate_fields(self, cfg: dict):
        cams = cfg.get("cameras", {})
        models = cfg.get("models", {})
        influx = cfg.get("influx", {})

        self._set_entry(self.ent_cam_face, cams.get("face", 0))
        self._set_entry(self.ent_cam_post, cams.get("posture", 1))
        self._set_entry(self.ent_cam_hands, cams.get("hands", 2))

        self._set_entry(self.ent_face_model, models.get("face_model_path", "outputs/facial_model.pkl"))
        self._set_entry(self.ent_hand_l, models.get("hand_left_model_path", "outputs/hand_left_model.pkl"))
        self._set_entry(self.ent_hand_r, models.get("hand_right_model_path", "outputs/hand_right_model.pkl"))
        self._set_entry(self.ent_post_model, models.get("posture_model_path", "outputs/posture_model.pkl"))

        self._set_entry(self.ent_influx_url, influx.get("url", "http://localhost:8086"))
        self._set_entry(self.ent_influx_org, influx.get("org", "ipvc"))
        self._set_entry(self.ent_influx_bucket, influx.get("bucket", "smartgov"))
        self._set_entry(self.ent_influx_token, influx.get("token", ""))

    def _read_fields(self) -> dict:
        cfg = json.loads(json.dumps(DEFAULT_CFG))  # deep copy

        cfg["cameras"]["face"] = _as_int(self.ent_cam_face.get(), 0)
        cfg["cameras"]["posture"] = _as_int(self.ent_cam_post.get(), 1)
        cfg["cameras"]["hands"] = _as_int(self.ent_cam_hands.get(), 2)

        cfg["models"]["face_model_path"] = self.ent_face_model.get().strip()
        cfg["models"]["hand_left_model_path"] = self.ent_hand_l.get().strip()
        cfg["models"]["hand_right_model_path"] = self.ent_hand_r.get().strip()
        cfg["models"]["posture_model_path"] = self.ent_post_model.get().strip()

        cfg["influx"]["url"] = self.ent_influx_url.get().strip()
        cfg["influx"]["org"] = self.ent_influx_org.get().strip()
        cfg["influx"]["bucket"] = self.ent_influx_bucket.get().strip()
        cfg["influx"]["token"] = self.ent_influx_token.get().strip()

        return cfg

    def _write_cfg(self, cfg: dict):
        self.cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    def _open_runtime(self):
        # tenta abrir a pasta runtime via explorer (Windows)
        try:
            import subprocess
            subprocess.Popen(["explorer", str(self.cfg_path.parent.resolve())])
        except Exception as e:
            messagebox.showerror("Runtime", f"Não foi possível abrir a pasta runtime.\n{e}")

    def on_tick(self, st, frames, show_video: bool):
        return
