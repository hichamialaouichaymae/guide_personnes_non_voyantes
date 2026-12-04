"""Entraîne / affine YOLO11n par transfert d'apprentissage et sauvegarde le meilleur modèle.

Exemples :
  # Fine-tuning simple sur un dataset préparé
  python train.py --data mon_dataset/data_fixed.yaml --name base

  # Fine-tuning plus long + sauvegarde explicite
  python train.py --data mon_dataset/data_fixed.yaml --name obstacles --epochs 80 --batch 8

  # Reprendre un modèle déjà affiné
  python train.py --data robust_data/data_robust.yaml --weights runs/train/base/weights/best.pt --name robuste

Le meilleur modèle (meilleure mAP sur validation) est toujours enregistré dans :
  runs/train/<name>/weights/best.pt
"""
import argparse
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="fichier data.yaml (ou data_fixed.yaml)")
    ap.add_argument("--weights", default="yolo11n.pt",
                    help="point de départ (transfer learning). yolo11n.pt par défaut")
    ap.add_argument("--epochs", type=int, default=60,
                    help="nombre d'époques (50-100 recommandé pour fine-tuning)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="baisse à 8 ou 4 si 'out of memory'")
    ap.add_argument("--device", default=None, help="cpu ou 0 pour le GPU")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="base")
    ap.add_argument("--patience", type=int, default=25,
                    help="early stopping : arrête si pas d'amélioration pendant N époques")
    ap.add_argument("--lr0", type=float, default=0.01, help="learning rate initial")
    ap.add_argument("--copy-best", action="store_true",
                    help="copie aussi le meilleur modèle dans models/best_<name>.pt")
    args = ap.parse_args()

    from ultralytics import YOLO

    print(f"[train] Transfert d'apprentissage depuis {args.weights}")
    print(f"[train] Dataset : {args.data}")
    print(f"[train] Époques : {args.epochs} | batch : {args.batch} | imgsz : {args.imgsz}")

    model = YOLO(args.weights)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project="runs/train",
        name=args.name,
        exist_ok=True,
        patience=args.patience,
        lr0=args.lr0,
        # Augmentations raisonnables pour obstacles de rue
        mosaic=1.0,
        mixup=0.1,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.3,
    )

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    last = save_dir / "weights" / "last.pt"

    print(f"\n=== Entraînement terminé ===")
    print(f"Meilleur modèle : {best}")
    print(f"Dernier modèle  : {last}")

    if args.copy_best and best.exists():
        out_dir = Path("models")
        out_dir.mkdir(exist_ok=True)
        dest = out_dir / f"best_{args.name}.pt"
        shutil.copy(best, dest)
        print(f"Copie sauvegardée : {dest}")

    print(f"\nTest en direct :")
    print(f'  python main.py --weights "{best}"')
    print(f"\nÉvaluation de robustesse :")
    print(f'  python robustness_eval.py --weights "{best}" --data {args.data}')


if __name__ == "__main__":
    main()
