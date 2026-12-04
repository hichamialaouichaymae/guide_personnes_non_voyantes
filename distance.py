"""Estimation de la distance à partir de la taille de la boîte englobante.

Modèle sténopé : distance = f_px * H_reel / h_px
 - f_px  : focale en pixels (calibrée avec calibrate.py, sinon déduite du champ de vision)
 - H_reel: hauteur réelle moyenne de la classe (config.KNOWN_HEIGHTS_M)
 - h_px  : hauteur de la boîte détectée en pixels

Renvoie aussi un indicateur de fiabilité pour que les alertes puissent signaler
les estimations peu fiables (objet coupé, boîte trop petite, classe inconnue...).
"""
import json
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import config


@dataclass
class DistanceResult:
    distance: Optional[float]   # mètres, ou None si impossible
    reliable: bool              # False si l'estimation est douteuse
    reason: str = ""            # explication courte si non fiable


class DistanceEstimator:
    def __init__(self, frame_w, frame_h):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.source = "champ de vision (HFOV=%.0f°)" % config.HFOV_DEG
        self.f_px = (frame_w / 2.0) / math.tan(math.radians(config.HFOV_DEG) / 2.0)
        if config.CALIBRATION_FILE.exists():
            try:
                data = json.loads(config.CALIBRATION_FILE.read_text())
                self.f_px = float(data["focal_px"]) * frame_h / float(data["frame_height"])
                self.source = "calibration (%s)" % config.CALIBRATION_FILE
            except Exception as e:  # fichier corrompu : on garde la valeur par défaut
                print("[distance] calibration illisible :", e)

    def _lookup_height(self, label: str) -> Optional[float]:
        """Recherche insensible à la casse et aux underscores."""
        key = label.lower().replace("_", " ").strip()
        if key in config.KNOWN_HEIGHTS_M:
            return config.KNOWN_HEIGHTS_M[key]
        # essai sans espaces
        key2 = key.replace(" ", "")
        for k, v in config.KNOWN_HEIGHTS_M.items():
            if k.replace(" ", "") == key2:
                return v
        return None

    def estimate(self, label, box_h_px, truncated=False, height_override=None,
                 box_w_px=None, conf=None) -> DistanceResult:
        """
        Renvoie un DistanceResult avec distance + fiabilité.

        Conditions de non-fiabilité :
        - classe sans hauteur connue
        - boîte trop petite (< 8 px)
        - objet clairement coupé par le bord (truncated=True)
        - rapport largeur/hauteur extrême (objet très allongé ou déformé)
        - confiance de détection faible
        """
        h_real = height_override or self._lookup_height(label)
        if h_real is None:
            return DistanceResult(None, False, "classe sans hauteur connue")
        if box_h_px < 8:
            return DistanceResult(None, False, "boîte trop petite")

        dist = self.f_px * h_real / box_h_px
        reliable = True
        reasons = []

        if truncated:
            # Objet coupé : la boîte est trop petite -> distance surestimée.
            dist *= 0.7
            reliable = False
            reasons.append("objet coupé")

        # Ratio aspect anormal
        if box_w_px is not None and box_h_px > 0:
            aspect = box_w_px / box_h_px
            if aspect > 6.0 or aspect < 0.12:
                reliable = False
                reasons.append("forme inhabituelle")

        # Confiance faible
        if conf is not None and conf < 0.45:
            reliable = False
            reasons.append("confiance faible")

        # Hauteurs très variables (bâtiments, arbres) -> estimation indicative seulement
        if h_real >= 4.0:
            reliable = False
            reasons.append("hauteur très variable")

        reason = ", ".join(reasons) if reasons else ""
        return DistanceResult(dist, reliable, reason)

    # Compatibilité avec l'ancien appel (renvoie seulement la distance)
    def estimate_legacy(self, label, box_h_px, truncated=False, height_override=None):
        res = self.estimate(label, box_h_px, truncated=truncated, height_override=height_override)
        return res.distance
