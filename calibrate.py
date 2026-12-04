"""Calibre la focale de TA caméra pour des distances précises.

Exemple : place une bouteille (hauteur 0.25 m) à 1.00 m de la caméra, puis :
    python calibrate.py --label bottle --height 0.25 --distance 1.0
Pour une personne debout entière à 3 m :
    python calibrate.py --label person --height 1.70 --distance 3.0
Le résultat est sauvegardé dans calibration.json et utilisé automatiquement par main.py.
"""
import argparse
import json
import time

import cv2
import numpy as np

import config
from detector import Detector
from main import open_source


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", default="person")
    p.add_argument("--height", type=float, required=True, help="hauteur réelle de l'objet (m)")
    p.add_argument("--distance", type=float, required=True, help="distance réelle caméra-objet (m)")
    p.add_argument("--source", default=str(config.CAMERA_INDEX))
    p.add_argument("--weights", default=config.MODEL_WEIGHTS)
    p.add_argument("--samples", type=int, default=40)
    args = p.parse_args()

    cap = open_source(args.source, config.FRAME_WIDTH, config.FRAME_HEIGHT)
    det = Detector(args.weights)
    heights, fh, t0 = [], None, time.time()
    print(f"Place '{args.label}' à {args.distance} m, entièrement visible. Mesure en cours (q pour annuler)...")
    while len(heights) < args.samples and time.time() - t0 < 60:
        ok, frame = cap.read()
        if not ok:
            break
        fh = frame.shape[0]
        c = [d for d in det.detect(frame) if d.label == args.label]
        if c:
            best = max(c, key=lambda d: d.conf)
            heights.append(best.y2 - best.y1)
            cv2.rectangle(frame, (int(best.x1), int(best.y1)), (int(best.x2), int(best.y2)), (0, 255, 0), 2)
        cv2.putText(frame, f"{len(heights)}/{args.samples}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Calibration", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()

    if len(heights) < 5:
        raise SystemExit("Pas assez de détections : améliore l'éclairage / la position et recommence.")
    h_px = float(np.median(heights))
    f_px = h_px * args.distance / args.height
    config.CALIBRATION_FILE.write_text(json.dumps({"focal_px": f_px, "frame_height": int(fh)}, indent=2))
    print(f"Hauteur médiane : {h_px:.1f} px -> focale = {f_px:.1f} px. Sauvegardé dans {config.CALIBRATION_FILE}")


if __name__ == "__main__":
    main()
