# src/menu.py
import tkinter as tk
import subprocess
import sys


def run_module(module_path: str):
    """Corre um módulo python tipo 'src.main' num processo à parte."""
    try:
        subprocess.run([sys.executable, "-m", module_path])
    except Exception as e:
        print(f"Erro a correr {module_path}: {e}")


def main():
    root = tk.Tk()
    root.title("SMART-GOV.HCA - Protótipo")
    root.geometry("420x520")
    root.minsize(420, 520)

    # --------- Título ---------
    tk.Label(
        root,
        text="SMART-GOV.HCA",
        font=("Segoe UI", 18, "bold")
    ).pack(pady=10)

    # Frame onde o “conteúdo” de cada página vai aparecer
    content = tk.Frame(root)
    content.pack(fill="both", expand=True, padx=10, pady=5)

    # ---------- helpers para mudar de página ----------
    def clear_content():
        for w in content.winfo_children():
            w.destroy()

    def show_home():
        clear_content()
        frame = tk.Frame(content)
        frame.pack(fill="both", expand=True)

        tk.Button(
            frame, text="Monitorizar",
            font=("Segoe UI", 11),
            command=show_monitor
        ).pack(fill="x", pady=5)

        tk.Button(
            frame, text="Capturar dados",
            font=("Segoe UI", 11),
            command=show_capture
        ).pack(fill="x", pady=5)

        tk.Button(
            frame, text="Treinar modelos",
            font=("Segoe UI", 11),
            command=show_train
        ).pack(fill="x", pady=5)

    def add_back_button(parent):
        tk.Button(
            parent, text="Voltar",
            command=show_home
        ).pack(pady=10)

    # ---------- página: Monitorizar ----------
    def show_monitor():
        clear_content()
        frame = tk.LabelFrame(content, text="Monitorizar", padx=10, pady=10)
        frame.pack(fill="both", expand=True)

        tk.Button(
            frame, text="Geral (Dashboard)",
            command=lambda: run_module("src.main")
        ).pack(fill="x", pady=3)

        tk.Button(
            frame, text="Só Tronco / Postura",
            command=lambda: run_module("src.posture.run_posture_model")
        ).pack(fill="x", pady=3)

        tk.Button(
            frame, text="Só Cara / Fadiga",
            command=lambda: run_module("src.face.run_facial_model")
        ).pack(fill="x", pady=3)

        tk.Button(
            frame, text="Só Mão Direita",
            command=lambda: run_module("src.right_hand.run_right_hand_model")
        ).pack(fill="x", pady=3)

        tk.Button(
            frame, text="Só Mão Esquerda",
            command=lambda: run_module("src.left_hand.run_left_hand_model")
        ).pack(fill="x", pady=3)

        add_back_button(content)

    # ---------- página: Capturar dados ----------
    def show_capture():
        clear_content()
        frame = tk.LabelFrame(content, text="Capturar dados (dataset)", padx=10, pady=10)
        frame.pack(fill="both", expand=True)

        tk.Button(
            frame, text="Capturar Postura",
            command=lambda: run_module("src.posture.collect_posture_data")
        ).pack(fill="x", pady=3)

        tk.Button(
            frame, text="Capturar Face / Fadiga",
            command=lambda: run_module("src.face.collect_facial_data")
        ).pack(fill="x", pady=3)

        tk.Button(
            frame, text="Capturar Mão Direita",
            command=lambda: run_module("src.right_hand.collect_right_hand_data")
        ).pack(fill="x", pady=3)

        tk.Button(
            frame, text="Capturar Mão Esquerda",
            command=lambda: run_module("src.left_hand.collect_left_hand_data")
        ).pack(fill="x", pady=3)

        add_back_button(content)

    # ---------- página: Treinar modelos ----------
    def show_train():
        clear_content()
        frame = tk.LabelFrame(content, text="Treinar modelos", padx=10, pady=10)
        frame.pack(fill="both", expand=True)

        tk.Button(
            frame, text="Treinar modelo Postura",
            command=lambda: run_module("src.posture.train_posture_model")
        ).pack(fill="x", pady=3)

        tk.Button(
            frame, text="Treinar modelo Face / Fadiga",
            command=lambda: run_module("src.face.train_facial_model")
        ).pack(fill="x", pady=3)

        tk.Button(
            frame, text="Treinar modelo Mão Direita",
            command=lambda: run_module("src.right_hand.train_right_hand_model")
        ).pack(fill="x", pady=3)

        tk.Button(
            frame, text="Treinar modelo Mão Esquerda",
            command=lambda: run_module("src.left_hand.train_left_hand_model")
        ).pack(fill="x", pady=3)

        add_back_button(content)

    show_home()

    tk.Button(root, text="Sair", command=root.destroy).pack(pady=10)

    root.mainloop()


if __name__ == "__main__":
    main()
