"""Détection d'objets avec YOLO11n (Ultralytics).

On conserve YOLO11n (déjà basé sur des CNN) et on l'affine par fine-tuning
sur les nouvelles classes d'obstacles. Pas besoin de créer un CNN from scratch.
"""
from dataclasses import dataclass
from typing import Optional

from ultralytics import YOLO

import config


@dataclass
class Detection:
    label: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float
    dist: Optional[float] = None
    direction: str = "center"
    level: Optional[str] = None        # danger / warning / info / None
    real: Optional[bool] = None        # None = non testé, True = objet réel, False = plat (photo ?)
    flat_score: Optional[float] = None
    reliable: bool = True              # estimation de distance fiable ?
    reliability_reason: str = ""       # pourquoi non fiable


class Detector:
    """Wrapper autour de YOLO11n. Les nouvelles classes arrivent via le fine-tuning."""

    def __init__(self, weights=config.MODEL_WEIGHTS, conf=config.CONF_THRESHOLD,
                 imgsz=config.IMG_SIZE, device=None):
        self.model = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.names = self.model.names

    def detect(self, frame_bgr):
        res = self.model.predict(frame_bgr, imgsz=self.imgsz, conf=self.conf,
                                 device=self.device, verbose=False)[0]
        out = []
        if res.boxes is None or len(res.boxes) == 0:
            return out
        xyxy = res.boxes.xyxy.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int)
        cf = res.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), c, p in zip(xyxy, cls, cf):
            label = self.names[int(c)]
            out.append(Detection(
                label=label,
                conf=float(p),
                x1=float(x1), y1=float(y1),
                x2=float(x2), y2=float(y2),
            ))
        return out
