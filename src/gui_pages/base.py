# src/gui_pages/base.py
from __future__ import annotations

from tkinter import ttk


class BasePage(ttk.Frame):
    def on_show(self):
        pass

    def on_hide(self):
        pass

    def on_tick(self, status, frames, show_video: bool):
        pass
