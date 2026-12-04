"""Attaques adversariales FGSM / PGD contre YOLOv8 / YOLO11 (sans étiquettes).

Principe (attaque "de disparition") : on modifie légèrement les pixels (|delta| <= eps) pour
FAIRE BAISSER les scores de confiance des meilleures détections du modèle.
 - FGSM : un seul pas dans la direction du signe du gradient.
 - PGD  : plusieurs petits pas + projection dans la boule L-infini de rayon eps.
Attaque "boîte blanche" = le pire cas pour ton modèle (l'attaquant connaît le modèle).
"""
import cv2
import numpy as np
import torch


def letterbox(img_bgr, size=640):
    h, w = img_bgr.shape[:2]
    r = size / max(h, w)
    nh, nw = max(1, int(round(h * r))), max(1, int(round(w * r)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    ph, pw = (32 - nh % 32) % 32, (32 - nw % 32) % 32
    padded = cv2.copyMakeBorder(resized, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, nh, nw


class YoloAttacker:
    def __init__(self, weights, device=None, topk=100):
        from ultralytics import YOLO
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = YOLO(weights).model.to(self.device).float().eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.topk = topk

    def _loss(self, x):
        out = self.net(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        if not (torch.is_tensor(out) and out.dim() == 3 and out.shape[1] < out.shape[2]):
            raise RuntimeError("Format de sortie non supporté pour l'attaque : utilise un modèle "
                               "YOLOv8 / YOLO11 (ex. yolo11n.pt).")
        best = out[:, 4:, :].max(dim=1).values              # meilleur score de classe par ancre
        return best.topk(min(self.topk, best.shape[1]), dim=1).values.sum()

    def attack(self, img_bgr, eps=4 / 255, steps=1, size=640):
        """steps=1 -> FGSM ; steps>1 -> PGD. Renvoie l'image attaquée (BGR uint8, taille d'origine du letterbox)."""
        padded, nh, nw = letterbox(img_bgr, size)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        x0 = torch.from_numpy(rgb).float().div(255).permute(2, 0, 1).unsqueeze(0).to(self.device)
        mask = torch.zeros_like(x0)
        mask[..., :nh, :nw] = 1.0                           # on ne perturbe pas le bourrage gris
        x = x0.clone()
        if steps > 1:
            x = (x0 + mask * torch.empty_like(x0).uniform_(-eps, eps)).clamp(0, 1)
            alpha = 2.5 * eps / steps
        else:
            alpha = eps
        for _ in range(steps):
            x.requires_grad_(True)
            loss = self._loss(x)
            grad, = torch.autograd.grad(loss, x)
            x = x.detach() - alpha * grad.sign() * mask      # descente : on réduit la confiance
            x = torch.min(torch.max(x, x0 - eps), x0 + eps).clamp(0, 1)
        adv = x.detach()[0, :, :nh, :nw].permute(1, 2, 0).cpu().numpy()
        adv = (adv * 255.0).round().astype(np.uint8)
        return cv2.cvtColor(adv, cv2.COLOR_RGB2BGR)
