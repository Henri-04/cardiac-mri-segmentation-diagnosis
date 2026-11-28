import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.colors import ListedColormap

# Une couleur par classe : fond transparent, RV rouge, Myo vert, LV bleu
OVERLAY_CMAP = ListedColormap([(0, 0, 0, 0), (1, 0, 0, 0.5), (0, 1, 0, 0.5), (0, 0, 1, 0.5)])


def plot_result(r, axes):
    # Dessine une image sur une ligne de 4 axes : image | GT | prédiction | prédiction superposée

    # 1. Image d'entrée
    axes[0].imshow(r["image"], cmap="gray")
    axes[0].set_title(r["name"], fontsize=8)

    # 2. Vérité terrain (ou un message s'il n'y en a pas)
    if r["gt"] is not None:
        axes[1].imshow(r["gt"], cmap="viridis", vmin=0, vmax=3)
    else:
        axes[1].text(0.5, 0.5, "Pas de GT", ha="center", va="center")
    axes[1].set_title("Vérité terrain (GT)", fontsize=9)

    # 3. Prédiction (mêmes couleurs que le GT)
    axes[2].imshow(r["pred"], cmap="viridis", vmin=0, vmax=3)
    axes[2].set_title("Prédiction", fontsize=9)

    # 4. Prédiction en couleur par-dessus l'image
    axes[3].imshow(r["image"], cmap="gray")
    axes[3].imshow(r["pred"], cmap=OVERLAY_CMAP, vmin=0, vmax=3, interpolation="nearest")
    axes[3].set_title("Superposition (RV rouge, Myo vert, LV bleu)", fontsize=9)

    for ax in axes:
        ax.axis("off")


def show_predictions(results, n=4):
    # Affiche les n premières images dans le notebook, et renvoie la figure (pour l'exporter)
    n = min(n, len(results))
    fig, axes = plt.subplots(n, 4, figsize=(12, 3 * n), squeeze=False)
    for i in range(n):
        plot_result(results[i], axes[i])
    fig.tight_layout()
    plt.show()
    return fig


def save_figure(r, path):
    # Sauvegarde la figure d'une image dans un PNG (sans l'afficher)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    plot_result(r, axes)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_mask_png(pred, path):
    # Sauvegarde un masque prédit avec le même codage que les GT :
    # classes 0 / 1 / 2 / 3 -> niveaux de gris 0 / 85 / 170 / 255
    Image.fromarray((pred * 85).astype(np.uint8)).save(path)
