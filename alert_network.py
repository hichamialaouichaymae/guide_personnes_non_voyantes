"""Petit réseau de neurones (ANN / MLP) pour améliorer la sélection des alertes.

Architecture :
  6 features -> 8 neurones (ReLU) -> 4 neurones (ReLU) -> 1 score (sigmoid)

Features utilisées :
  0. distance inversée (plus proche = plus grand)
  1. niveau de danger (danger=1, warning=0.55, info=0.18)
  2. priorité de la classe (person, voiture, escalier...)
  3. fiabilité de l'estimation de distance
  4. confiance de détection
  5. score "objet réel" (liveness)

Le réseau est initialisé de façon déterministe pour que le comportement
soit déjà correct sans entraînement. On pourra plus tard l'entraîner
sur des logs d'utilisation.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

import config

LEVEL_TO_NUM = {"danger": 1.0, "warning": 0.55, "info": 0.18, None: 0.0}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -12, 12)))


def _relu(x):
    return np.maximum(0.0, x)


class AlertANN:
    """MLP 6 → 8 → 4 → 1 avec poids construits pour un comportement contrôlé."""

    def __init__(self):
        # Couche 1 : chaque neurone se spécialise un peu
        # Colonnes = features [dist_inv, level, priority, reliable, conf, real]
        self.W1 = np.array([
            [1.4, 0.9, 0.5, 0.3, 0.2, 0.2],   # neurone "urgence globale"
            [1.6, 0.3, 0.2, 0.2, 0.1, 0.1],   # très sensible à la distance
            [0.4, 1.5, 0.3, 0.2, 0.1, 0.1],   # très sensible au niveau
            [0.5, 0.4, 1.3, 0.2, 0.1, 0.1],   # très sensible à la priorité classe
            [0.3, 0.3, 0.2, 1.0, 0.2, 0.1],   # fiabilité
            [0.3, 0.2, 0.2, 0.2, 1.0, 0.1],   # confiance
            [0.9, 0.8, 0.7, 0.3, 0.2, 0.4],   # combinaison
            [0.6, 0.5, 0.4, 0.3, 0.2, 0.8],   # objet réel
        ], dtype=np.float32).T   # shape (6, 8)

        self.b1 = np.array([-0.55, -0.45, -0.45, -0.4, -0.3, -0.3, -0.5, -0.35], dtype=np.float32)

        self.W2 = np.array([
            [0.7, 0.6, 0.5, 0.4, 0.25, 0.2, 0.55, 0.3],
            [0.5, 0.7, 0.4, 0.3, 0.2, 0.15, 0.45, 0.25],
            [0.4, 0.3, 0.6, 0.5, 0.2, 0.15, 0.4, 0.2],
            [0.35, 0.3, 0.3, 0.25, 0.35, 0.3, 0.35, 0.4],
        ], dtype=np.float32).T   # shape (8, 4)

        self.b2 = np.array([-0.35, -0.3, -0.3, -0.25], dtype=np.float32)

        self.W3 = np.array([[0.85], [0.75], [0.7], [0.55]], dtype=np.float32)
        self.b3 = np.array([-0.55], dtype=np.float32)

    def _features(self, det) -> np.ndarray:
        dist = det.dist if det.dist is not None else 11.0
        dist_inv = float(np.clip(1.0 / (1.0 + dist / 2.3), 0.0, 1.0))

        level = LEVEL_TO_NUM.get(det.level, 0.0)
        priority = 1.0 if det.label.lower() in getattr(config, "PRIORITY_LABELS", set()) else 0.12
        reliable = 1.0 if getattr(det, "reliable", True) else 0.28
        conf = float(np.clip(getattr(det, "conf", 0.6), 0.0, 1.0))
        real = getattr(det, "real", None)
        real_feat = 1.0 if real is True else (0.22 if real is False else 0.55)

        return np.array([dist_inv, level, priority, reliable, conf, real_feat], dtype=np.float32)

    def score(self, det) -> float:
        x = self._features(det)
        h1 = _relu(x @ self.W1 + self.b1)
        h2 = _relu(h1 @ self.W2 + self.b2)
        return float(_sigmoid(h2 @ self.W3 + self.b3)[0])

    def rank(self, detections: List) -> List:
        if not detections:
            return []
        scored = [(self.score(d), d) for d in detections]
        scored.sort(key=lambda t: (-t[0], t[1].dist if t[1].dist is not None else 99.0))
        return [d for _, d in scored]


_default_ann: Optional[AlertANN] = None


def get_alert_ann() -> AlertANN:
    global _default_ann
    if _default_ann is None:
        _default_ann = AlertANN()
    return _default_ann
