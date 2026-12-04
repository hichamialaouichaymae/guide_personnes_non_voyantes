"""Mesure la ROBUSTESSE d'un ou plusieurs modèles : mAP sur images propres, floues, bruitées,
sombres, et sous attaque adversariale (FGSM / PGD).

Exemples :
  python robustness_eval.py --weights yolo11n.pt --data coco128.yaml --max-images 64
  python robustness_eval.py --weights yolo11n.pt runs/train/robuste/weights/best.pt --data data.yaml
Sorties : runs/robustness/results.csv, results.md et results.png
"""
import argparse
import csv
import shutil
from functools import partial
from pathlib import Path

import cv2
import yaml

from dataset_utils import copy_label, first_split_path, list_images
from perturbations import gaussian_blur, gaussian_noise, low_light, motion_blur

# (nom, fonction image->image) ; les attaques sont ajoutées dynamiquement
STATIC_CONDITIONS = [
    ("propre", None),
    ("flou_sigma1", partial(gaussian_blur, sigma=1)),
    ("flou_sigma2", partial(gaussian_blur, sigma=2)),
    ("flou_sigma3", partial(gaussian_blur, sigma=3)),
    ("flou_mouvement_k15", partial(motion_blur, ksize=15, angle=0)),
    ("bruit_sigma15", partial(gaussian_noise, sigma=15, seed=0)),
    ("bruit_sigma30", partial(gaussian_noise, sigma=30, seed=0)),
    ("faible_luminosite", partial(low_light, factor=0.35, gamma=1.5)),
]
ATTACK_CONDITIONS = [("FGSM_eps2", 2, 1), ("FGSM_eps4", 4, 1), ("FGSM_eps8", 8, 1), ("PGD_eps4", 4, 10)]


def build_condition(images, out_dir, fn):
    """Écrit une copie transformée du jeu de validation + ses étiquettes."""
    img_dir, lbl_dir = out_dir / "images", out_dir / "labels"
    if img_dir.exists() and len(list(img_dir.glob("*"))) == len(images):
        return                                                   # déjà généré (cache)
    shutil.rmtree(out_dir, ignore_errors=True)
    img_dir.mkdir(parents=True); lbl_dir.mkdir(parents=True)
    for p in images:
        img = cv2.imread(str(p))
        if img is None:
            continue
        out = img if fn is None else fn(img)
        stem = p.stem
        cv2.imwrite(str(img_dir / f"{stem}.png"), out)           # PNG : aucune perte
        copy_label(p, lbl_dir, stem)


def evaluate(weights, cond_dir, names, args):
    from ultralytics import YOLO
    yml = cond_dir / "data.yaml"
    yml.write_text(yaml.safe_dump({"path": str(cond_dir.resolve()), "train": "images",
                                   "val": "images", "names": names}))
    m = YOLO(weights).val(data=str(yml), imgsz=args.imgsz, batch=args.batch, device=args.device,
                          workers=0, plots=False, verbose=False, project=str(cond_dir / "val"),
                          name="run", exist_ok=True)
    return float(m.box.map50), float(m.box.map)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", default=["yolo11n.pt"])
    ap.add_argument("--data", default="coco128.yaml", help="yaml du dataset (utilise la clé 'val')")
    ap.add_argument("--out", default="runs/robustness")
    ap.add_argument("--max-images", type=int, default=0, help="0 = toutes les images de validation")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-attacks", action="store_true", help="saute FGSM/PGD (plus rapide)")
    args = ap.parse_args()

    from ultralytics.data.utils import check_det_dataset
    data = check_det_dataset(args.data)
    images = list_images(first_split_path(data, "val"))
    if args.max_images:
        images = images[: args.max_images]
    print(f"[eval] {len(images)} images de validation | modèles : {args.weights}")
    out = Path(args.out)
    tags = [Path(w).parent.parent.name if Path(w).name == "best.pt" else Path(w).stem for w in args.weights]
    results = {t: {} for t in tags}

    # 1) conditions non adversariales : images générées une seule fois, partagées entre modèles
    for name, fn in STATIC_CONDITIONS:
        d = out / "shared" / name
        build_condition(images, d, fn)
        for w, t in zip(args.weights, tags):
            results[t][name] = evaluate(w, d, data["names"], args)
            print(f"[eval] {t:>20} | {name:<20} mAP50={results[t][name][0]:.3f}")

    # 2) attaques : générées contre CHAQUE modèle (boîte blanche = pire cas)
    if not args.no_attacks:
        from attacks import YoloAttacker
        for w, t in zip(args.weights, tags):
            attacker = YoloAttacker(w, device=args.device)
            for name, eps255, steps in ATTACK_CONDITIONS:
                d = out / t / name
                fn = partial(attacker.attack, eps=eps255 / 255.0, steps=steps, size=args.imgsz)
                build_condition(images, d, fn)
                results[t][name] = evaluate(w, d, data["names"], args)
                print(f"[eval] {t:>20} | {name:<20} mAP50={results[t][name][0]:.3f}")

    # 3) rapports
    conds = list(next(iter(results.values())).keys())
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["condition"] + [f"{t}_mAP50" for t in tags] + [f"{t}_mAP50-95" for t in tags])
        for c in conds:
            wr.writerow([c] + [f"{results[t][c][0]:.4f}" for t in tags] + [f"{results[t][c][1]:.4f}" for t in tags])
    lines = ["| Condition | " + " | ".join(f"{t} (mAP50)" for t in tags) + " |",
             "|---|" + "---|" * len(tags)]
    for c in conds:
        lines.append(f"| {c} | " + " | ".join(f"{results[t][c][0]:.3f}" for t in tags) + " |")
    (out / "results.md").write_text("\n".join(lines))
    print("\n" + "\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    x = np.arange(len(conds)); wbar = 0.8 / len(tags)
    plt.figure(figsize=(max(8, len(conds) * 1.0), 5))
    for i, t in enumerate(tags):
        plt.bar(x + i * wbar, [results[t][c][0] for c in conds], wbar, label=t)
    plt.xticks(x + wbar * (len(tags) - 1) / 2, conds, rotation=45, ha="right")
    plt.ylabel("mAP@0.5"); plt.title("Robustesse : flou, bruit, attaques"); plt.legend(); plt.tight_layout()
    plt.savefig(out / "results.png", dpi=150)
    print(f"\nRésultats : {out/'results.csv'} | {out/'results.md'} | {out/'results.png'}")

    # Résumé comparatif si plusieurs modèles (modèle initial vs modèle amélioré)
    if len(tags) >= 2:
        print("\n=== Comparaison modèle initial vs modèle amélioré ===")
        base, improved = tags[0], tags[-1]
        for c in ["propre", "flou_sigma2", "bruit_sigma15", "faible_luminosite"]:
            if c in results[base] and c in results[improved]:
                b, i = results[base][c][0], results[improved][c][0]
                delta = i - b
                print(f"  {c:<22} {base}: {b:.3f}  ->  {improved}: {i:.3f}  (Δ {delta:+.3f})")


if __name__ == "__main__":
    main()
