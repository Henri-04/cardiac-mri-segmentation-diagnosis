import json
import torch

from .unet import UNetPaper


def load_model(weights_path, config_path, device):
    # Reconstruit le modèle à partir de sa config d'entraînement, puis charge les poids
    with open(config_path) as f:
        config = json.load(f)

    model = UNetPaper(num_classes=config["num_classes"], base_channels=config["base_channels"])

    # map_location : permet de charger sur CPU des poids sauvegardés sur GPU
    model.load_state_dict(torch.load(weights_path, map_location=device))

    model.to(device)
    model.eval()  # Mode évaluation : BatchNorm utilise ses statistiques apprises
    return model


@torch.no_grad()  # Pas de calcul de gradient pendant l'inférence (plus rapide, moins de mémoire)
def predict(model, loader, device):
    # Prédit un masque pour chaque image du loader.
    # Renvoie une liste de dictionnaires, un par image :
    #   name  : nom du fichier
    #   image : image (H, W) en numpy, valeurs dans [0, 1]
    #   gt    : masque GT (H, W) en numpy, ou None s'il n'y a pas de GT
    #   pred  : masque prédit (H, W) en numpy, classes 0 / 1 / 2 / 3
    results = []

    for imgs, gts, names in loader:
        h, w = imgs.shape[-2:]
        assert h % 16 == 0 and w % 16 == 0, \
            f"Les images doivent avoir une taille divisible par 16 (ici {h}x{w})"

        logits = model(imgs.to(device))           # (N, 4, H, W) : un score par classe
        preds = torch.argmax(logits, dim=1).cpu()  # (N, H, W) : classe de score maximal

        for i in range(len(names)):
            results.append({
                "name": names[i],
                "image": imgs[i, 0].numpy(),
                "gt": gts[i].numpy() if gts[i].numel() > 0 else None,
                "pred": preds[i].numpy(),
            })

    return results
