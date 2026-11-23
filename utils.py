import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import torchvision
import os
import skimage.transform as skiTransf
from progressBar import printProgressBar
import scipy.io as sio
import pdb
import time
from os.path import isfile, join
import statistics
from PIL import Image
from medpy.metric.binary import dc, hd, asd, assd
import scipy.spatial

# from scipy.spatial.distance import directed_hausdorff


labels = {0: 'Background', 1: 'Foreground'}

#dice loss -> ne pas utiliser car non différentiable 
# +problème binaire 
def computeDSC(pred, gt):
    dscAll = []
    pdb.set_trace()
    for i_b in range(pred.shape[0]):
        pred_id = pred[i_b, 1, :]
        gt_id = gt[i_b, 0, :]
        dscAll.append(dc(pred_id.cpu().data.numpy(), gt_id.cpu().data.numpy()))

    DSC = np.asarray(dscAll)

    return DSC.mean()

#obtenir liste des images
def getImageImageList(imagesFolder):
    if os.path.exists(imagesFolder):
        imageNames = [f for f in os.listdir(imagesFolder) if isfile(join(imagesFolder, f))]

    imageNames.sort()

    return imageNames

#mettre en gpu 
def to_var(x):
    if torch.cuda.is_available():
        x = x.cuda()
    return Variable(x)


def DicesToDice(Dices):
    sums = Dices.sum(dim=0)
    return (2 * sums[0] + 1e-8) / (sums[1] + 1e-8)


def predToSegmentation(pred):
    Max = pred.max(dim=1, keepdim=True)[0]
    x = pred / Max
    # pdb.set_trace()
    return (x == 1).float()


def getTargetSegmentation(batch):
    # input is 1-channel of values between 0 and 1
    # values are as follows : 0, 0.33333334, 0.6666667 and 0.94117647
    # output is 1 channel of discrete values : 0, 1, 2 and 3

    denom = 0.33333334  # for ACDC this value
    return (batch / denom).round().long().squeeze()


from scipy import ndimage


def inference(net, img_batch, modelName, epoch):
    total = len(img_batch)
    net.eval()

    softMax = nn.Softmax().cuda()
    CE_loss = nn.CrossEntropyLoss().cuda()

    losses = []
    for i, data in enumerate(img_batch):

        printProgressBar(i, total, prefix="[Inference] Getting segmentations...", length=30)
        images, labels, img_names = data

        images = to_var(images)
        labels = to_var(labels)

        net_predictions = net(images)
        segmentation_classes = getTargetSegmentation(labels)
        CE_loss_value = CE_loss(net_predictions, segmentation_classes)
        losses.append(CE_loss_value.cpu().data.numpy())
        pred_y = softMax(net_predictions)
        masks = torch.argmax(pred_y, dim=1)

        path = os.path.join('./Results/Images/', modelName, str(epoch))

        if not os.path.exists(path):
            os.makedirs(path)

        torchvision.utils.save_image(
            torch.cat([images.data, labels.data, masks.view(labels.shape[0], 1, 256, 256).data / 3.0]),
            os.path.join(path, str(i) + '.png'), padding=0)

    printProgressBar(total, total, done="[Inference] Segmentation Done !")

    losses = np.asarray(losses)

    return losses.mean()


class MaskToTensor(object):
    def __call__(self, img):
        return torch.from_numpy(np.array(img, dtype=np.int32)).float()



## ------- implementation custom de la dice loss ------

import torch
import torch.nn as nn
import torch.nn.functional as F

class SoftDiceLoss(nn.Module):
    def __init__(self, num_classes=4, include_background=False, smooth=1e-5):
        super(SoftDiceLoss, self).__init__()
        self.num_classes = num_classes
        self.include_background = include_background
        self.smooth = smooth
        self.softmax = nn.Softmax(dim=1)

    def forward(self, logits, targets):
        # Sécurité si getTargetSegmentation().squeeze() a supprimé la dimension batch (batch_size=1)
        if targets.ndim == 2:
            targets = targets.unsqueeze(0)

        probs = self.softmax(logits)
        targets_one_hot = F.one_hot(targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        # On ignore le canal 0 (fond) pour équilibrer les 3 structures cardiaques
        start_idx = 0 if self.include_background else 1
        probs = probs[:, start_idx:]
        targets_one_hot = targets_one_hot[:, start_idx:]

        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_one_hot, dims)
        cardinality = torch.sum(probs + targets_one_hot, dims)

        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice_per_class.mean()


def computeMulticlassDSC(logits, targets, num_classes=4):
    """Remplace computeDSC de utils.py pour suivre le score Dice réel (sans le fond)."""
    with torch.no_grad():
        if targets.ndim == 2:
            targets = targets.unsqueeze(0)
        probs = F.softmax(logits, dim=1)
        hard_preds = predToSegmentation(probs)  # Réutilisation directe de utils.py
        targets_one_hot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        intersection = torch.sum(hard_preds[:, 1:] * targets_one_hot[:, 1:], dims)
        cardinality = torch.sum(hard_preds[:, 1:] + targets_one_hot[:, 1:], dims)

        dsc = (2.0 * intersection + 1e-8) / (cardinality + 1e-8)
        return dsc.cpu().numpy()  # Retourne un tableau de 3 scores (VD, Myocarde, VG)



##### nouvelle loss

class FocalTverskyCELoss(nn.Module):
    def __init__(
        self,
        num_classes=4,
        class_weights=None,
        gamma_ce=2.0,
        alpha=0.3,
        beta=0.7,
        gamma_tversky=1.33,
        lambda_ce=1.0,
        lambda_tversky=1.0,
        include_background=False,
        smooth=1e-5,
    ):
        """
        Combinaison Weighted Focal Cross-Entropy + Batch Focal Tversky Loss.

        Paramètres :
        - class_weights  : liste ou tenseur de taille num_classes (ex: [0.2, 1.0, 1.5, 1.0]).
        - gamma_ce       : exposant focal pour la CE (0.0 = Weighted CE standard, 2.0 = Focal CE).
        - alpha, beta    : poids des Faux Positifs (alpha) et Faux Négatifs (beta).
                           alpha=0.3, beta=0.7 favorise le rappel (évite de trouer Myo/VD).
        - gamma_tversky  : exposant focal sur (1 - TI) (>= 1.0 pour éviter l'explosion de gradient).
        - lambda_ce, lambda_tversky : pondération relative entre les deux termes.
        """
        super().__init__()
        self.num_classes = num_classes
        self.gamma_ce = gamma_ce
        self.alpha = alpha
        self.beta = beta
        self.gamma_tversky = gamma_tversky
        self.lambda_ce = lambda_ce
        self.lambda_tversky = lambda_tversky
        self.include_background = include_background
        self.smooth = smooth

        if class_weights is not None:
            weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
            # register_buffer déplace automatiquement les poids sur le GPU lors de .to(device)
            self.register_buffer("class_weights", weights_tensor)
        else:
            self.class_weights = None

    def forward(self, logits, targets):
        # Passage forcé en float32 pour la stabilité numérique sous AMP
        logits = logits.float()
        if targets.ndim == 2:
            targets = targets.unsqueeze(0)

        # ---------------------------------------------------------
        # 1. Weighted Focal Cross-Entropy (échelle pixel)
        # ---------------------------------------------------------
        # CE non pondérée par pixel pour extraire la vraie probabilité pt = exp(-CE)
        ce_per_pixel = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_per_pixel)
        focal_ce = ((1.0 - pt) ** self.gamma_ce) * ce_per_pixel

        if self.class_weights is not None:
            pixel_weights = self.class_weights[targets]
            # Normalisation par la somme des poids (identique à nn.CrossEntropyLoss)
            loss_ce = (focal_ce * pixel_weights).sum() / pixel_weights.sum().clamp_min(1e-6)
        else:
            loss_ce = focal_ce.mean()

        # ---------------------------------------------------------
        # 2. Batch Focal Tversky Loss (échelle région)
        # ---------------------------------------------------------
        probs = F.softmax(logits, dim=1)
        targets_one_hot = (
            F.one_hot(targets, num_classes=self.num_classes)
            .permute(0, 3, 1, 2)
            .float()
        )

        start_idx = 0 if self.include_background else 1
        probs = probs[:, start_idx:]
        targets_one_hot = targets_one_hot[:, start_idx:]

        # Somme sur le batch et les dimensions spatiales (B, H, W) -> 1 valeur par classe
        dims = (0, 2, 3)
        tp = torch.sum(probs * targets_one_hot, dims)
        fp = torch.sum(probs * (1.0 - targets_one_hot), dims)
        fn = torch.sum((1.0 - probs) * targets_one_hot, dims)

        tversky_index = (tp + self.smooth) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth
        )
        # Clamp léger pour éviter 0**gamma instable en rétropropagation
        focal_tversky = torch.pow((1.0 - tversky_index).clamp_min(1e-6), self.gamma_tversky)
        loss_tversky = focal_tversky.mean()

        return self.lambda_ce * loss_ce + self.lambda_tversky * loss_tversky