import os
os.environ["MPLBACKEND"] = "Agg"  # evita problemas de backend

import matplotlib.pyplot as plt
import numpy as np

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def plot_bar(labels, values, title, outpath):
    plt.figure()
    plt.bar(labels, values)
    plt.title(title)
    plt.ylabel("Nº amostras")
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()
    print("[OK] guardado:", outpath)

def plot_cm(cm, labels, title, outpath):
    plt.figure()
    plt.imshow(cm)
    plt.title(title)
    plt.xticks(range(len(labels)), labels)
    plt.yticks(range(len(labels)), labels)
    plt.xlabel("Predito")
    plt.ylabel("Real")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()
    print("[OK] guardado:", outpath)

def main():
    print("[INFO] cwd:", os.getcwd())

    outdir = "outputs"
    ensure_dir(outdir)

    # Distribuições (dos teus logs)
    plot_bar(["OK", "FADIGA"], [60477, 34745],
             "Face: distribuição de classes", f"{outdir}/fig_dist_face.png")

    plot_bar(["normal", "risco", "má"], [45895, 18975, 30352],
             "Posture: distribuição de classes", f"{outdir}/fig_dist_posture.png")

    plot_bar(["normal", "risco", "má"], [43979, 26238, 7097],
             "Right hand: distribuição de classes", f"{outdir}/fig_dist_right_hand.png")

    plot_bar(["normal", "risco", "má"], [82, 4016, 8650],
             "Left hand: distribuição de classes", f"{outdir}/fig_dist_left_hand.png")

    # Matrizes de confusão (dos teus logs)
    cm_face = np.array([[11877, 0],
                        [2, 7166]])
    plot_cm(cm_face, ["ok", "fadiga"], "Confusion matrix: Face",
            f"{outdir}/fig_cm_face.png")

    cm_posture = np.array([[9179, 0, 0],
                           [0, 3795, 0],
                           [0, 1, 6070]])
    plot_cm(cm_posture, ["normal", "risco", "má"], "Confusion matrix: Posture",
            f"{outdir}/fig_cm_posture.png")

    cm_right = np.array([[10080, 1, 0],
                         [1, 3846, 1],
                         [0, 0, 1534]])
    plot_cm(cm_right, ["normal", "risco", "má"], "Confusion matrix: Right hand",
            f"{outdir}/fig_cm_right_hand.png")

    cm_left = np.array([[12, 1, 0],
                        [0, 419, 0],
                        [0, 0, 2118]])
    plot_cm(cm_left, ["normal", "risco", "má"], "Confusion matrix: Left hand",
            f"{outdir}/fig_cm_left_hand.png")

    print("[DONE] figuras criadas em:", os.path.abspath(outdir))

if __name__ == "__main__":
    main()
