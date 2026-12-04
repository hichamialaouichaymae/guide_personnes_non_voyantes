"""Répare le data.yaml d'un dataset téléchargé (Roboflow, Kaggle...) : chemins ABSOLUS.
(Les chemins relatifs '../train/images' fournis par Roboflow causent la plupart des erreurs.)

Usage : python prepare_dataset.py chemin/vers/dossier_du_dataset
"""
import sys
from pathlib import Path

import yaml


def pick(root, *candidates):
    for c in candidates:
        if (root / c / "images").exists():
            return f"{c}/images"
    return None


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    root = Path(sys.argv[1]).resolve()
    src = root / "data.yaml"
    if not src.exists():
        raise SystemExit(f"data.yaml introuvable dans {root}")
    cfg = yaml.safe_load(src.read_text())
    train = pick(root, "train")
    val = pick(root, "valid", "val", "validation")
    test = pick(root, "test")
    if not train or not val:
        raise SystemExit("Structure attendue : train/images, train/labels, valid/images, valid/labels")
    new = {"path": str(root), "train": train, "val": val, "names": cfg["names"]}
    if test:
        new["test"] = test
    out = root / "data_fixed.yaml"
    out.write_text(yaml.safe_dump(new, allow_unicode=True))
    names = new["names"]
    print(f"OK -> {out}\nClasses ({len(names)}) : {names}")
    print(f"Entraîne avec : python train.py --data \"{out}\"")


if __name__ == "__main__":
    main()
