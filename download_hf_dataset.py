
"""Télécharge et prépare le dataset Abtinzandi/Obstacle-Detection-Dataset-YOLO
depuis Hugging Face pour le fine-tuning de YOLO11n.

Usage :
  pip install datasets huggingface_hub
  python download_hf_dataset.py --out obstacle_dataset

Puis :
  python prepare_dataset.py obstacle_dataset
  python train.py --data obstacle_dataset/data_fixed.yaml --name obstacles --epochs 60
"""
import argparse
import json
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="obstacle_dataset")
    ap.add_argument("--max-train", type=int, default=0, help="limite le nombre d'images train (0 = toutes)")
    ap.add_argument("--repo", default="Abtinzandi/Obstacle-Detection-Dataset-YOLO")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[download] Téléchargement de {args.repo} ...")
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("Installe d'abord : pip install datasets huggingface_hub")

    # Le dataset est fourni avec des fichiers images + labels YOLO
    # On essaie d'abord le téléchargement via snapshot (plus fiable pour les gros jeux)
    try:
        from huggingface_hub import snapshot_download
        local = snapshot_download(repo_id=args.repo, repo_type="dataset",
                                  local_dir=str(out / "_raw"), local_dir_use_symlinks=False)
        print(f"[download] snapshot dans {local}")
    except Exception as e:
        print(f"[download] snapshot_download échoué ({e}), essai via datasets...")
        ds = load_dataset(args.repo)
        print(ds)
        raise SystemExit("Utilise plutôt le snapshot ou télécharge manuellement depuis Hugging Face.")

    # Cherche data.yaml et la structure train/valid/test
    raw = Path(local)
    yaml_candidates = list(raw.rglob("data.yaml"))
    if yaml_candidates:
        print(f"[download] data.yaml trouvé : {yaml_candidates[0]}")
        # Si la structure est déjà bonne, on peut juste copier
        for split in ("train", "valid", "val", "test"):
            src = raw / split
            if src.exists():
                dest = out / ("valid" if split == "val" else split)
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(src, dest)
                print(f"  copié {split} -> {dest}")
        src_yaml = yaml_candidates[0]
        shutil.copy(src_yaml, out / "data.yaml")
    else:
        print("[download] Structure non standard, vérifie manuellement le dossier _raw/")
        print("           Puis place train/images, train/labels, valid/images, valid/labels")
        print("           et crée un data.yaml avec les 25 classes.")

    print(f"\n[download] Terminé. Prépare le dataset :")
    print(f"  python prepare_dataset.py {out}")
    print(f"  python train.py --data {out}/data_fixed.yaml --name obstacles --epochs 60 --batch 8")


if __name__ == "__main__":
    main()
