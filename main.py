"""Assistant pour personnes non-voyantes : détection + distance + alertes vocales (webcam).

Touches : q/ESC quitter | b flou (démo robustesse) | n bruit | l liveness on/off | v voix on/off | s capture
"""
import argparse
import os
import time

import cv2

import config
from alerts import AlertManager, Speaker
from detector import Detector
from distance import DistanceEstimator
from perturbations import gaussian_blur, gaussian_noise

BLUR_LEVELS = [0, 1, 2, 3, 5]
COLORS = {"danger": (0, 0, 255), "warning": (0, 165, 255), "info": (0, 200, 0), None: (200, 200, 200)}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default=str(config.CAMERA_INDEX), help="index caméra (0,1..) ou chemin d'une vidéo")
    p.add_argument("--weights", default=config.MODEL_WEIGHTS, help="poids YOLO (ex: runs/train/robuste/weights/best.pt)")
    p.add_argument("--conf", type=float, default=config.CONF_THRESHOLD)
    p.add_argument("--imgsz", type=int, default=config.IMG_SIZE)
    p.add_argument("--width", type=int, default=config.FRAME_WIDTH)
    p.add_argument("--height", type=int, default=config.FRAME_HEIGHT)
    p.add_argument("--device", default=None, help="cpu, 0 (GPU)... (auto par défaut)")
    p.add_argument("--no-voice", action="store_true", help="désactive la voix (affichage console seulement)")
    p.add_argument("--liveness", action="store_true", help="active le test objet réel / photo (plus lent)")
    p.add_argument("--flat-threshold", type=float, default=0.04, help="relief minimal pour être 'réel'")
    p.add_argument("--live-every", type=int, default=10, help="recalcule la profondeur toutes les N images")
    return p.parse_args()


def open_source(src, width, height):
    if src.isdigit():
        idx = int(src)
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la source '{src}'. Essaie --source 1 ou ferme les autres "
                         "applications qui utilisent la caméra.")
    return cap


def direction_of(cx, width):
    return "left" if cx < width / 3 else ("right" if cx > 2 * width / 3 else "center")


def level_of(det, frame_h):
    if det.dist is not None:
        if det.dist < config.DIST_DANGER:
            return "danger"
        if det.dist < config.DIST_WARNING:
            return "warning"
        if det.dist <= config.DIST_MAX:
            return "info"
        return None
    # classe sans hauteur connue : repli sur la fraction de hauteur occupée dans l'image
    frac = (det.y2 - det.y1) / frame_h
    return "danger" if frac > 0.6 else ("warning" if frac > 0.3 else None)


def main():
    args = parse_args()
    cap = open_source(args.source, args.width, args.height)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("La caméra ne renvoie aucune image.")
    fh, fw = frame.shape[:2]

    detector = Detector(args.weights, args.conf, args.imgsz, args.device)
    dist_est = DistanceEstimator(fw, fh)
    speaker = Speaker(enabled=not args.no_voice)
    alerts = AlertManager(speaker)
    print(f"[info] Image {fw}x{fh} | focale : {dist_est.f_px:.0f} px ({dist_est.source})")

    live = None
    if args.liveness:
        try:
            from liveness import LivenessChecker
            live = LivenessChecker(device=args.device if args.device in ("cpu", "cuda") else None)
        except Exception as e:
            print("[liveness] désactivé :", e)

    blur_idx, noise_on = 0, False
    depth, frame_idx, fps, t_prev = None, 0, 0.0, time.time()
    speaker.say("Système prêt")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        # Dégradations optionnelles pour DÉMONTRER la robustesse en direct
        if BLUR_LEVELS[blur_idx] > 0:
            frame = gaussian_blur(frame, BLUR_LEVELS[blur_idx])
        if noise_on:
            frame = gaussian_noise(frame, 20.0)

        dets = detector.detect(frame)

        if live is not None and dets and (depth is None or frame_idx % args.live_every == 0):
            depth = live.depth_map(frame)

        for d in dets:
            truncated = d.y1 <= 2 or d.y2 >= fh - 2
            box_h = d.y2 - d.y1
            box_w = d.x2 - d.x1
            res = dist_est.estimate(d.label, box_h, truncated=truncated,
                                    box_w_px=box_w, conf=d.conf)
            d.dist = res.distance
            d.reliable = res.reliable
            d.reliability_reason = res.reason
            d.direction = direction_of((d.x1 + d.x2) / 2, fw)
            d.level = level_of(d, fh)
            if live is not None and depth is not None:
                d.flat_score = live.relief_score(depth, d)
                if d.flat_score is not None:
                    d.real = d.flat_score >= args.flat_threshold

        alerts.update(dets)

        # ---------------- Affichage ----------------
        for d in dets:
            color = COLORS[d.level] if d.real is not False else (150, 150, 150)
            p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
            cv2.rectangle(frame, p1, p2, color, 2)
            txt = d.label + (f" {d.dist:.1f}m" if d.dist is not None else "")
            if not getattr(d, "reliable", True) and d.dist is not None:
                txt += "?"
            if d.flat_score is not None:
                txt += f" {'REEL' if d.real else 'PHOTO?'}({d.flat_score:.2f})"
            cv2.putText(frame, txt, (p1[0], max(15, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        hud = f"FPS {fps:.0f} | flou {BLUR_LEVELS[blur_idx]} | bruit {'ON' if noise_on else 'off'} | " \
              f"liveness {'ON' if live else 'off'} | voix {'ON' if speaker.enabled else 'off'}"
        cv2.putText(frame, hud, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
        cv2.imshow("Assistant non-voyants (q = quitter)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("b"):
            blur_idx = (blur_idx + 1) % len(BLUR_LEVELS)
        elif key == ord("n"):
            noise_on = not noise_on
        elif key == ord("v"):
            speaker.enabled = not speaker.enabled
        elif key == ord("s"):
            name = f"capture_{int(time.time())}.jpg"
            cv2.imwrite(name, frame)
            print("capture enregistrée :", name)
        elif key == ord("l") and args.liveness and live is None:
            print("[liveness] non chargé : relance avec --liveness")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
