"""Fonctions utilitaires pour manipuler des datasets au format YOLO."""
import os
import shutil
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(path):
    """Liste les images d'un dossier (récursif) ou d'un fichier .txt (une image par ligne)."""
    path = Path(path)
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.suffix.lower() in IMG_EXT)
    if path.suffix == ".txt":
        return [Path(l.strip()) for l in path.read_text().splitlines() if l.strip()]
    raise ValueError(f"Chemin d'images invalide : {path}")


def label_path_for(img_path):
    """/.../images/x.jpg -> /.../labels/x.txt (convention YOLO)."""
    sa, sb = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
    s = str(img_path)
    if sa in s:
        s = sb.join(s.rsplit(sa, 1))
    return Path(s).with_suffix(".txt")


def copy_label(img_src, dst_labels_dir, dst_stem):
    lp = label_path_for(img_src)
    if lp.exists():
        shutil.copy(lp, Path(dst_labels_dir) / f"{dst_stem}.txt")


def first_split_path(data_dict, split="val"):
    v = data_dict[split]
    return v[0] if isinstance(v, (list, tuple)) else v
