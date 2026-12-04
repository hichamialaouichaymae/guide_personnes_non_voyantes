# Assistant pour personnes non-voyantes (deep learning, YOLO, Python)

Prototype PC : la webcam détecte les objets, estime leur distance, et **alerte à la voix**
(« Attention ! personne à 1,4 mètre, devant vous »). Un module de **robustesse** teste le modèle
sous flou, bruit, faible luminosité et attaques adversariales (FGSM / PGD), puis on le renforce.

## 1. Installation (Windows / Linux / macOS, Python 3.9 – 3.12)

```bash
python -m venv venv
venv\Scripts\activate          # Linux/macOS : source venv/bin/activate
pip install -r requirements.txt
python selftest.py              # vérifie l'installation (sans caméra)
```
GPU NVIDIA (optionnel, bien plus rapide) : installe PyTorch CUDA depuis https://pytorch.org avant `pip install -r requirements.txt`.

## 2. Lancer la démo webcam

```bash
python main.py                   # webcam 0, voix activée
python main.py --source 1        # autre caméra
python main.py --source video.mp4
python main.py --no-voice        # sans voix (texte en console)
python main.py --liveness        # + test objet réel / photo (plus lent)
```
Touches : `q` quitter · `b` ajoute du flou (0→1→2→3→5) · `n` bruit · `v` voix on/off · `s` capture.
Au premier lancement, `yolo11n.pt` (modèle pré-entraîné COCO) est téléchargé automatiquement.

**Voix française** : Windows → Paramètres › Heure et langue › Voix › ajouter le français.
Linux : `sudo apt install espeak-ng`. Sans voix, les alertes restent affichées en console.

### Distances précises : calibre ta caméra (1 minute)
La distance est déduite de la taille de la boîte : `d = focale × hauteur_réelle / hauteur_pixels`.
Sans calibration, la focale est déduite d'un champ de vision typique (65°) : l'erreur peut atteindre 20-30 %.
```bash
# bouteille (0,25 m) posée à 1,00 m de la caméra
python calibrate.py --label bottle --height 0.25 --distance 1.0
```
Le fichier `calibration.json` est ensuite utilisé automatiquement.
Astuce : à ton bureau, une personne est coupée par l'image (distance faussée). Teste avec une
bouteille, une chaise, un ordinateur... ou recule pour être entier dans l'image.

## 3. Pipeline complet pour prouver la pertinence du modèle

```bash
# A. Mesurer le modèle de base (COCO128 : petit dataset de démo, téléchargé tout seul)
python robustness_eval.py --weights yolo11n.pt --data coco128.yaml --max-images 64

# B. Avec TON dataset (voir §4) : réparer les chemins, entraîner le modèle de base
python prepare_dataset.py mon_dataset
python train.py --data mon_dataset/data_fixed.yaml --name base

# C. Fabriquer l'entraînement robuste (flou léger, bruit, mouvement, sombre, JPEG + attaques)
python make_robust_dataset.py --data mon_dataset/data_fixed.yaml --out robust_data --adv --weights runs/train/base/weights/best.pt
python train.py --data robust_data/data_robust.yaml --name robuste

# D. Comparer base vs robuste sous perturbations et attaques
python robustness_eval.py --weights runs/train/base/weights/best.pt runs/train/robuste/weights/best.pt --data mon_dataset/data_fixed.yaml

# E. Utiliser le modèle robuste en direct
python main.py --weights runs/train/robuste/weights/best.pt
```
Résultats : `runs/robustness/results.csv`, `results.md` (tableau pour ton rapport) et `results.png`.

**Méthodologie (important pour que ta preuve soit valable)**
- Le flou/bruit/attaques servent d'abord à **tester** sur un jeu de validation/test **séparé** ; on les ajoute à
  l'entraînement seulement comme **défense** (augmentation + entraînement adversarial).
- Ne valide jamais sur des images qui ont servi à l'entraînement (ni sur leurs copies floues).
- Les attaques sont « boîte blanche » (l'attaquant connaît le modèle) : c'est le pire cas.
- Un modèle pertinent = mAP élevé sur images propres **et** chute limitée sous perturbation, nettement
  meilleure que le modèle de base.

## 4. Où trouver des images (datasets) pour améliorer la détection

| Source | Contenu | Lien |
|---|---|---|
| **COCO** | 80 classes (personnes, voitures, vélos, chaises...), base de YOLO | https://cocodataset.org |
| **Open Images** | millions d'images annotées, téléchargement par classe | https://storage.googleapis.com/openimages/web/index.html |
| **Roboflow Universe – Sidewalk Obstacles Detection (SOD)** | 10 000 images, 22 obstacles de trottoir pour malvoyants (personne, voiture, poteau, borne, bordure, banc...) | https://universe.roboflow.com/lamao/sod-enect |
| **Roboflow Universe – Sidewalk obstacles (Blindspot)** | 30 classes dont poubelle, cône, borne sphérique, vélo, camion | https://universe.roboflow.com/blindspot-fmcu0/sidewalk-obstacles |
| **Roboflow Universe – Sidewalk obstacles (test005)** | obstacles de trottoir (CC BY 4.0) | https://universe.roboflow.com/test005-73tvc/sidewalk-obstacles-c1uoc |
| **Roboflow Universe – Barcelona Streets** | passages piétons, trous, route ; pensé pour l'aide aux malvoyants | https://universe.roboflow.com/bielglasses/barcelona-streets |
| **Roboflow Universe – Sidewalk Detection** | guidage de malvoyants sur trottoirs (CC BY 4.0) | https://universe.roboflow.com/viz-kxwrm/sidewalk-detection-d54fs |
| **Roboflow Universe – obstacles (esera)** | 2 502 images, 5 classes (CC BY 4.0) | https://universe.roboflow.com/esera/obstacles-iu0mb |
| **Roboflow Universe – Obstacle (Altair)** | 2 800 images, classe unique « Obstacle » (CC BY 4.0) | https://universe.roboflow.com/altair/obstacle-u1elb |
| **Article scientifique** (YOLO pour obstacles extérieurs, malvoyants) | étude de référence sur un dataset d'obstacles de trottoir | https://arxiv.org/abs/2312.07571 |
| **Hugging Face – Obstacle-Detection-Dataset-YOLO** | 24 326 images, 25 classes d'obstacles de trottoir (idéal pour fine-tuning) | https://huggingface.co/datasets/Abtinzandi/Obstacle-Detection-Dataset-YOLO |

**Fine-tuning recommandé (meilleure première étape)** :
```bash
# 1. Télécharger le dataset (ou manuellement depuis Hugging Face)
python download_hf_dataset.py --out obstacle_dataset
# 2. Réparer les chemins
python prepare_dataset.py obstacle_dataset
# 3. Fine-tuner YOLO11n (transfert d'apprentissage)
python train.py --data obstacle_dataset/data_fixed.yaml --name obstacles --epochs 60 --batch 8
# 4. Utiliser le modèle
python main.py --weights runs/train/obstacles/weights/best.pt
```
YOLO est déjà basé sur des CNN : inutile de créer un réseau from scratch. Le fine-tuning suffit pour ajouter les nouvelles classes.


**Comment télécharger depuis Roboflow Universe** : ouvre la page → *Dataset* → *Download Dataset* →
format **YOLOv8** (compatible YOLO11) → *Download zip* (compte gratuit nécessaire) → décompresse dans `mon_dataset/`
→ `python prepare_dataset.py mon_dataset`.

Vérifie toujours la **licence** de chaque dataset avant publication. Idée originale pour ton projet :
ajoute **tes propres photos** (rues, trottoirs de ta ville, intérieur) annotées avec Roboflow, CVAT ou LabelImg.
Remarque : changer les classes (ex. SOD) = affinage depuis `yolo11n.pt` avec `train.py`, les classes COCO d'origine seront remplacées par celles du dataset.

## 5. Limites à connaître (à mentionner dans ton rapport)
- **Distance** : estimation monoculaire (taille moyenne supposée). Précision typique ±10-30 %. Pour un
  produit réel : capteur ultrason/LiDAR/ToF ou caméra stéréo.
- **Objet réel vs photo** (`--liveness`) : heuristique par profondeur monoculaire (Depth Anything V2). Elle
  n'est pas infaillible (une photo peut « paraître » en relief). Elle est désactivée par défaut : en cas
  de doute pour un utilisateur non-voyant, mieux vaut une fausse alerte qu'une alerte manquée.
- **Sécurité** : prototype de recherche, il ne remplace pas une canne blanche ni un chien guide.

## 6. Structure
```
main.py               démo webcam (détection + distance + voix)
calibrate.py          calibration de la focale
detector.py           YOLO          distance.py   estimation de distance
alerts.py             voix + bips   liveness.py   réel / photo (option)
perturbations.py      flou, bruit, mouvement, faible luminosité, JPEG
attacks.py            FGSM / PGD    robustness_eval.py  tableau mAP par condition
make_robust_dataset.py  jeu d'entraînement robuste    train.py  entraînement
prepare_dataset.py    répare data.yaml    selftest.py  vérification rapide
config.py             tous les réglages (seuils, hauteurs réelles, noms français)
```

## 7. Problèmes fréquents
- *Caméra introuvable* : `--source 1`, ferme Zoom/Teams/navigateur qui utilisent la caméra.
- *Pas de voix française* : voir §2 ; sinon `--no-voice`.
- *Out of memory à l'entraînement* : `--batch 4` ou `--imgsz 480`.
- *Entraînement lent* : GPU conseillé ; sinon réduis `--epochs` et utilise Google Colab (GPU gratuit).
- *Erreur de chemins dans data.yaml* : lance `prepare_dataset.py`.
- *Attaques : « Format de sortie non supporté »* : utilise un modèle YOLOv8 / YOLO11 (`yolo11n.pt`).
