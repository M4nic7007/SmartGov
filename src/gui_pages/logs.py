# src/gui_pages/logs.py
from __future__ import annotations

from pathlib import Path
from tkinter import messagebox
from tkinter import ttk

from .base import BasePage


class LogsPage(BasePage):
    def __init__(self, master):
        super().__init__(master, style="Main.TFrame")

        self.log_path = self._resolve_log_path()

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=1)

        hdr = ttk.Frame(self, style="Main.TFrame")
        hdr.grid(row=0, column=0, sticky="ew", pady=(4, 14))
        hdr.grid_columnconfigure(0, weight=1)

        ttk.Label(hdr, text="Logs", style="Title.TLabel").grid(row=0, column=0, sticky="w")

        btns = ttk.Frame(hdr, style="Main.TFrame")
        btns.grid(row=0, column=1, sticky="e")

        ttk.Button(btns, text="Recarregar", command=self.load_log).grid(row=0, column=0, padx=(0, 10))
        ttk.Button(btns, text="Copiar", command=self.copy_all).grid(row=0, column=1, padx=(0, 10))
        ttk.Button(btns, text="Abrir", command=self.open_log_file).grid(row=0, column=2, padx=(0, 10))
        ttk.Button(btns, text="Limpar", command=self.clear_log, style="Danger.TButton").grid(row=0, column=3)

        body = ttk.Frame(self, style="Main.TFrame")
        body.grid(row=1, column=0, sticky="nsew")
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(0, weight=1)

        # Text widget com scrollbar (tk.Text é melhor que ttk)
        import tkinter as tk
        self.txt = tk.Text(body, wrap="none", height=20)
        self.txt.grid(row=0, column=0, sticky="nsew")

        yscroll = ttk.Scrollbar(body, orient="vertical", command=self.txt.yview)
        yscroll.grid(row=0, column=1, sticky="ns")
        self.txt.configure(yscrollcommand=yscroll.set)

        self.lbl_path = ttk.Label(self, text=f"LOG: {self.log_path}", style="Muted.TLabel")
        self.lbl_path.grid(row=2, column=0, sticky="w", pady=(10, 0))

        self.load_log()

    def _resolve_log_path(self) -> Path:
        rt = getattr(self.master, "runtime_dir", None)
        if rt:
            return Path(rt) / "app.log"
        return Path("runtime") / "app.log"

    def load_log(self):
        path = self.log_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text("", encoding="utf-8")

        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            messagebox.showerror("Logs", f"Não foi possível ler o log.\n{e}")
            return

        self.txt.delete("1.0", "end")
        self.txt.insert("1.0", content)
        self.txt.see("end")
        self.lbl_path.configure(text=f"LOG: {self.log_path}")

    def copy_all(self):
        content = self.txt.get("1.0", "end-1c")
        self.clipboard_clear()
        self.clipboard_append(content)
        messagebox.showinfo("Logs", "Logs copiados para a área de transferência.")

    def open_log_file(self):
        # tenta master.open_log_file()
        if hasattr(self.master, "open_log_file") and callable(getattr(self.master, "open_log_file")):
            self.master.open_log_file()
            return
        try:
            import subprocess
            subprocess.Popen(["notepad", str(self.log_path.resolve())])
        except Exception as e:
            messagebox.showerror("Logs", f"Não foi possível abrir o log.\n{e}")

    def clear_log(self):
        if not messagebox.askyesno("Logs", "Limpar o ficheiro de log?"):
            return
        try:
            self.log_path.write_text("", encoding="utf-8")
            self.load_log()
        except Exception as e:
            messagebox.showerror("Logs", f"Não foi possível limpar o log.\n{e}")

    def on_tick(self, st, frames, show_video: bool):
        return
