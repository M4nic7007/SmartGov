import os
import numpy as np
import matplotlib.pyplot as plt

os.environ["MPLBACKEND"] = "Agg"

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)

def main():
    # -----------------------------
    # Dados (dos teus logs)
    # -----------------------------
    # Contagens por classe (datasets)
    face_counts = {"OK": 60477, "FADIGA": 34745}
    posture_counts = {"normal": 45895, "risco": 18975, "má": 30352}
    right_counts = {"normal": 43979, "risco": 26238, "má": 7097}
    left_counts = {"normal": 82, "risco": 4016, "má": 8650}

    # Matrizes de confusão (teste)
    cm_face = np.array([[11877, 0],
                        [2, 7166]])
    cm_posture = np.array([[9179, 0, 0],
                           [0, 3795, 0],
                           [0, 1, 6070]])
    cm_right = np.array([[10080, 1, 0],
                         [1, 3846, 1],
                         [0, 0, 1534]])
    cm_left = np.array([[12, 1, 0],
                        [0, 419, 0],
                        [0, 0, 2118]])

    # -----------------------------
    # Gráfico A: Linhas (contagens por classe)
    # -----------------------------
    # Para comparar tudo com o mesmo eixo X, usamos as classes 3-níveis
    # e colocamos o Face num gráfico separado (ou com NaN no "má").
    x = ["normal/OK", "risco/FADIGA", "má"]  # eixo X unificado (interpretação na legenda/caption)

    # Mapear: para face só há OK e FADIGA (2 pontos); o 3º fica NaN
    face_line = [face_counts["OK"], face_counts["FADIGA"], np.nan]
    posture_line = [posture_counts["normal"], posture_counts["risco"], posture_counts["má"]]
    right_line = [right_counts["normal"], right_counts["risco"], right_counts["má"]]
    left_line = [left_counts["normal"], left_counts["risco"], left_counts["má"]]

    plt.figure()
    plt.plot(x, posture_line, marker="o", label="Posture (3 classes)")
    plt.plot(x, right_line, marker="o", label="Right hand (3 classes)")
    plt.plot(x, left_line, marker="o", label="Left hand (3 classes)")
    plt.plot(x, face_line, marker="o", label="Face (OK/FADIGA)")

    plt.title("Comparação das distribuições de classes (nº de amostras)")
    plt.ylabel("Nº amostras")
    plt.xlabel("Classes (mapeamento unificado)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "fig_compare_class_counts_lines.png"), dpi=300)
    plt.close()

    # -----------------------------
    # Gráfico B: Erros no teste (off-diagonal)
    # -----------------------------
    def count_errors(cm):
        return int(cm.sum() - np.trace(cm))

    modules = ["Face", "Posture", "Right hand", "Left hand"]
    errors = [count_errors(cm_face), count_errors(cm_posture), count_errors(cm_right), count_errors(cm_left)]

    plt.figure()
    plt.bar(modules, errors)
    plt.title("Erros no teste (hold-out temporal)")
    plt.ylabel("Nº erros (off-diagonal)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "fig_compare_test_errors.png"), dpi=300)
    plt.close()

    print("[OK] guardado:", os.path.abspath(os.path.join(OUTDIR, "fig_compare_class_counts_lines.png")))
    print("[OK] guardado:", os.path.abspath(os.path.join(OUTDIR, "fig_compare_test_errors.png")))

if __name__ == "__main__":
    main()
