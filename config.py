"""Configuration globale du projet (modifie ici les valeurs par défaut)."""
from pathlib import Path

# ---------------- Modèle ----------------
MODEL_WEIGHTS = "yolo11n.pt"   # téléchargé automatiquement au premier lancement
CONF_THRESHOLD = 0.40
IMG_SIZE = 640

# ---------------- Caméra ----------------
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
HFOV_DEG = 65.0                # champ de vision horizontal d'une webcam typique
CALIBRATION_FILE = Path("calibration.json")

# ---------------- Seuils de distance (mètres) ----------------
DIST_DANGER = 2.0              # < 2 m  -> alerte urgente (bip + voix)
DIST_WARNING = 5.0             # 2-5 m  -> alerte normale
DIST_MAX = 12.0                # 5-12 m -> information "au loin" ; au-delà : ignoré

# ---------------- Alertes ----------------
COOLDOWN_URGENT = 2.0          # secondes avant de répéter une alerte urgente
COOLDOWN_NORMAL = 5.0          # secondes avant de répéter une alerte normale
MIN_GAP_BETWEEN_MESSAGES = 1.5

# ---------------- Hauteurs réelles moyennes (mètres) ----------------
# Servent à estimer la distance : distance = focale_px * hauteur_réelle / hauteur_boîte_px
# Clés en minuscules pour matching insensible à la casse
KNOWN_HEIGHTS_M = {
    # Classes COCO classiques
    "person": 1.70, "bicycle": 1.00, "car": 1.50, "motorcycle": 1.20,
    "bus": 3.20, "truck": 3.30, "traffic light": 0.90, "fire hydrant": 0.75,
    "stop sign": 0.75, "bench": 0.90, "cat": 0.30, "dog": 0.55,
    "backpack": 0.50, "suitcase": 0.65, "bottle": 0.25, "cup": 0.10,
    "chair": 0.90, "couch": 0.85, "potted plant": 0.60, "bed": 0.60,
    "dining table": 0.75, "toilet": 0.70, "tv": 0.50, "laptop": 0.25,
    "cell phone": 0.15, "refrigerator": 1.80,
    # Classes fréquentes des datasets "obstacles sur trottoir"
    "ashcan": 0.90, "waste_container": 1.00, "fire_hydrant": 0.75,
    "stop_sign": 0.75, "traffic_light": 0.90, "tricycle": 1.10,
    "motorbike": 1.20, "warning_column": 0.80, "reflective_cone": 0.70,
    "spherical_roadblock": 0.60, "street_light": 4.00, "pole": 3.00,
    # Classes du dataset Abtinzandi/Obstacle-Detection-Dataset-YOLO (25 classes)
    "bike": 1.00,
    "building": 8.00,
    "stairs": 1.50,
    "traffic sign": 0.80,
    "electrical pole": 4.00,
    "road": 0.05,                # surface, peu fiable pour la distance
    "dustbin": 0.95,
    "manhole": 0.15,
    "tree": 4.50,
    "guard rail": 1.10,
    "pedestrian crosswalk": 0.05,
    "traffic cone": 0.70,
    "teraffic barrel": 0.90,     # orthographe du dataset
    "traffic barrel": 0.90,
    "plant pot": 0.45,
    "electrical box": 0.80,
    "bicycle rack": 1.00,
}

# ---------------- Noms français pour la voix ----------------
LABELS_FR = {
    # COCO
    "person": "personne", "bicycle": "vélo", "car": "voiture",
    "motorcycle": "moto", "bus": "bus", "truck": "camion",
    "traffic light": "feu de circulation", "fire hydrant": "borne d'incendie",
    "stop sign": "panneau stop", "bench": "banc", "cat": "chat", "dog": "chien",
    "backpack": "sac à dos", "suitcase": "valise", "bottle": "bouteille",
    "cup": "tasse", "chair": "chaise", "couch": "canapé",
    "potted plant": "plante", "bed": "lit", "dining table": "table",
    "toilet": "toilettes", "tv": "télévision", "laptop": "ordinateur",
    "cell phone": "téléphone", "refrigerator": "réfrigérateur",
    "ashcan": "poubelle", "waste_container": "poubelle",
    "fire_hydrant": "borne d'incendie", "stop_sign": "panneau stop",
    "traffic_light": "feu de circulation", "tricycle": "tricycle",
    "motorbike": "moto", "warning_column": "poteau de signalisation",
    "reflective_cone": "cône", "spherical_roadblock": "borne sphérique",
    "street_light": "lampadaire", "pole": "poteau", "tree": "arbre",
    "curb": "bordure", "stairs": "escalier", "hole": "trou",
    # Dataset Abtinzandi (noms exacts + variantes)
    "bike": "vélo",
    "building": "bâtiment",
    "traffic sign": "panneau de signalisation",
    "electrical pole": "poteau électrique",
    "road": "route",
    "dustbin": "poubelle",
    "manhole": "plaque d'égout",
    "guard rail": "garde-corps",
    "pedestrian crosswalk": "passage piéton",
    "traffic cone": "cône de signalisation",
    "teraffic barrel": "baril de signalisation",
    "traffic barrel": "baril de signalisation",
    "plant pot": "pot de plante",
    "electrical box": "boîtier électrique",
    "bicycle rack": "rack à vélos",
}

# Classes considérées comme obstacles prioritaires (plus d'attention dans les alertes)
PRIORITY_LABELS = {
    "person", "car", "truck", "bus", "motorcycle", "bike", "bicycle",
    "stairs", "manhole", "traffic cone", "teraffic barrel", "traffic barrel",
    "dog", "dustbin", "electrical pole", "pole", "guard rail",
}
