"""Fabrique un jeu d'entraînement ROBUSTE = images originales + copies dégradées (flou, bruit,
mouvement, faible luminosité, JPEG) + (option) copies adversariales FGSM/PGD.
La validation reste PROPRE et séparée : c'est elle (et le test) qui prouve la pertinence.

Améliorations :
- meilleure répartition des dégradations
- option pour limiter le nombre d'images (utile avec le gros dataset Hugging Face)
- conservation des noms de classes exacts

Exemple :
  python make_robust_dataset.py --data mon_dataset/data_fixed.yaml --out robust_data
  python make_robust_dataset.py --data mon_dataset/data_fixed.yaml --out robust_data --adv --weights runs/train/base/weights/best.pt
  python make_robust_dataset.py --data mon_dataset/data_fixed.yaml --out robust_data --max-images 4000
Puis :  python train.py --data robust_data/data_robust.yaml --name robuste
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from dataset_utils import copy_label, first_split_path, list_images
from perturbations import random_degradation


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="yaml du dataset d'origine")
    ap.add_argument("--out", default="robust_data")
    ap.add_argument("--adv", action="store_true", help="ajoute des copies adversariales (plus long)")
    ap.add_argument("--adv-fraction", type=float, default=0.25, help="part des images attaquées")
    ap.add_argument("--weights", default="yolo11n.pt", help="modèle utilisé pour générer les attaques")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-images", type=int, default=0,
                    help="limite le nombre d'images d'entraînement (0 = toutes)")
    args = ap.parse_args()

    from ultralytics.data.utils import check_det_dataset
    data = check_det_dataset(args.data)
    train_src = first_split_path(data, "train")
    images = list_images(train_src)
    if args.max_images and len(images) > args.max_images:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(images), args.max_images, replace=False)
        images = [images[i] for i in sorted(idx)]
        print(f"[robust] limité à {len(images)} images d'entraînement")

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)

    def make(name, items, fn):
        img_dir, lbl_dir = out / name / "images", out / name / "labels"
        shutil.rmtree(out / name, ignore_errors=True)
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        for i, p in enumerate(items):
            img = cv2.imread(str(p))
            if img is None:
                continue
            stem = f"{name}_{p.stem}"
            cv2.imwrite(str(img_dir / f"{stem}.png"), fn(img))
            copy_label(p, lbl_dir, stem)
            if (i + 1) % 200 == 0:
                print(f"  {name}: {i+1}/{len(items)}")
        return str(img_dir.resolve())

    print(f"[robust] {len(images)} images d'entraînement -> copies dégradées")
    train_dirs = [
        str(Path(train_src).resolve()),
        make("degraded", images, lambda im: random_degradation(im, rng)),
    ]

    if args.adv:
        from attacks import YoloAttacker
        attacker = YoloAttacker(args.weights)
        n = max(1, int(len(images) * args.adv_fraction))
        subset = [images[i] for i in rng.choice(len(images), n, replace=False)]

        def adv_fn(im):
            eps = float(rng.choice([2, 4, 8])) / 255.0
            steps = int(rng.choice([1, 5]))
            return attacker.attack(im, eps=eps, steps=steps, size=args.imgsz)

        print(f"[robust] {n} images adversariales (FGSM/PGD)")
        train_dirs.append(make("adversarial", subset, adv_fn))

    val_dir = str(Path(first_split_path(data, "val")).resolve())
    cfg = {
        "path": str(out.resolve()),
        "train": train_dirs,
        "val": val_dir,
        "names": data["names"],
    }
    if data.get("test"):
        cfg["test"] = first_split_path(data, "test")
    yml = out / "data_robust.yaml"
    out.mkdir(parents=True, exist_ok=True)
    yml.write_text(yaml.safe_dump(cfg, allow_unicode=True))
    print(f"[robust] Terminé -> {yml}")
    print(f"Entraîne avec : python train.py --data {yml} --name robuste --weights runs/train/base/weights/best.pt")


if __name__ == "__main__":
    main()
