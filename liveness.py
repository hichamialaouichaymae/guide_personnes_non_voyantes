"""Objet réel ou photo/écran ? (heuristique basée sur une carte de profondeur monoculaire).

Idée : un objet réel a du relief (nez, épaules, volume...), alors qu'une photo imprimée
ou un écran est plan. On estime une carte de profondeur relative avec Depth Anything V2
(Small), on prend la zone de l'objet, on ajuste un PLAN par moindres carrés et on mesure
l'écart restant (relief). Écart faible => objet plat => "photo probable".

LIMITE : c'est une heuristique. Un modèle de profondeur monoculaire peut "imaginer" du relief
sur une photo. Règle le seuil (--flat-threshold) en regardant les scores affichés.
"""
import cv2
import numpy as np

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"


class LivenessChecker:
    def __init__(self, model_id=MODEL_ID, device=None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print("[liveness] chargement du modèle de profondeur (1er lancement : téléchargement)...")
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()

    def depth_map(self, frame_bgr):
        """Carte de profondeur relative normalisée [0,1] (1 = proche), taille de l'image."""
        from PIL import Image
        torch = self.torch
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=Image.fromarray(rgb), return_tensors="pt").to(self.device)
        with torch.no_grad():
            pred = self.model(**inputs).predicted_depth          # (1, h, w)
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=frame_bgr.shape[:2], mode="bicubic", align_corners=False
        ).squeeze().cpu().numpy()
        lo, hi = np.percentile(pred, 2), np.percentile(pred, 98)
        return np.clip((pred - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

    @staticmethod
    def relief_score(depth, det):
        """Écart-type résiduel de la profondeur après retrait du meilleur plan (zone centrale 80 %)."""
        h, w = depth.shape
        bw, bh = det.x2 - det.x1, det.y2 - det.y1
        x1 = int(max(0, det.x1 + 0.1 * bw)); x2 = int(min(w, det.x2 - 0.1 * bw))
        y1 = int(max(0, det.y1 + 0.1 * bh)); y2 = int(min(h, det.y2 - 0.1 * bh))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        crop = cv2.resize(depth[y1:y2, x1:x2], (32, 32), interpolation=cv2.INTER_AREA)
        yy, xx = np.mgrid[0:32, 0:32]
        A = np.stack([xx.ravel(), yy.ravel(), np.ones(32 * 32)], axis=1).astype(np.float64)
        z = crop.ravel().astype(np.float64)
        coef, *_ = np.linalg.lstsq(A, z, rcond=None)
        return float(np.std(z - A @ coef))
