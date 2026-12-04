"""Vérifications rapides SANS caméra ni modèle : python selftest.py

Couvre :
- estimation de distance + fiabilité
- perturbations
- construction des messages d'alerte
- réseau de neurones d'alertes (ANN)
- priorités des classes
"""
import numpy as np

import config
from alert_network import AlertANN, get_alert_ann
from alerts import AlertManager, build_message
from distance import DistanceEstimator, DistanceResult
from perturbations import gaussian_blur, gaussian_noise, jpeg_compress, low_light, motion_blur, random_degradation


class FakeDet:
    def __init__(self, label, dist, direction, level, reliable=True, conf=0.8):
        self.label = label
        self.dist = dist
        self.direction = direction
        self.level = level
        self.real = None
        self.reliable = reliable
        self.reliability_reason = "" if reliable else "test"
        self.conf = conf


class FakeSpeaker:
    enabled = True

    def __init__(self):
        self.said = []

    def say(self, text, urgent=False):
        self.said.append((text, urgent))


def main():
    print("=== 1. Distance + fiabilité ===")
    est = DistanceEstimator(640, 480)
    d = est.estimate("person", 240)
    print(f"focale={est.f_px:.0f}px -> personne 240px : {d.distance:.2f} m (fiable={d.reliable})")
    assert d.distance is not None and d.reliable

    r = est.estimate("inconnu", 100)
    assert r.distance is None and not r.reliable
    print("classe inconnue : OK")

    r2 = est.estimate("person", 100, truncated=True)
    r3 = est.estimate("person", 100, truncated=False)
    assert r2.distance < r3.distance and not r2.reliable
    print("objet coupé (moins fiable) : OK")

    r4 = est.estimate("Traffic Cone", 80)
    assert r4.distance is not None
    print(f"Traffic Cone 80px : {r4.distance:.2f} m")

    r5 = est.estimate("building", 200)
    assert r5.distance is not None and not r5.reliable
    print(f"building (hauteur variable) : fiable={r5.reliable}")

    print("\n=== 2. Perturbations ===")
    img = (np.random.default_rng(0).random((120, 160, 3)) * 255).astype(np.uint8)
    rng = np.random.default_rng(1)
    for name, out in [
        ("flou", gaussian_blur(img, 2)),
        ("mouvement", motion_blur(img, 9, 30)),
        ("bruit", gaussian_noise(img, 20, 0)),
        ("sombre", low_light(img)),
        ("jpeg", jpeg_compress(img, 20)),
        ("aleatoire", random_degradation(img, rng)),
    ]:
        assert out.shape == img.shape and out.dtype == np.uint8, name
        assert not np.array_equal(out, img), name
    assert np.array_equal(gaussian_blur(img, 0), img)
    print("perturbations : OK")

    print("\n=== 3. Alertes + ANN ===")
    sp = FakeSpeaker()
    am = AlertManager(sp)
    dets = [
        FakeDet("car", 8.0, "left", "info"),
        FakeDet("person", 1.4, "center", "danger"),
    ]
    am.update(dets)
    assert sp.said and "Attention" in sp.said[0][0] and sp.said[0][1] is True, sp.said
    print("message urgent :", sp.said[0][0])

    n = len(sp.said)
    am.update(dets)
    assert len(sp.said) == n  # cooldown
    print("cooldown respecté : OK")

    # Test du réseau de neurones
    ann = get_alert_ann()
    score_danger = ann.score(FakeDet("person", 1.2, "center", "danger"))
    score_info = ann.score(FakeDet("car", 9.0, "left", "info"))
    print(f"score ANN danger proche : {score_danger:.3f}")
    print(f"score ANN info loin     : {score_info:.3f}")
    assert score_danger > score_info, "le danger doit avoir un score plus élevé"
    print("ANN : le danger est bien prioritaire")

    ranked = ann.rank(dets)
    assert ranked[0].label == "person"
    print("classement ANN : OK")

    msg = build_message(FakeDet("stairs", 1.2, "center", "danger", reliable=False))
    assert "très proche" in msg or "Attention" in msg
    print("message non fiable :", msg)

    assert "person" in config.PRIORITY_LABELS
    assert "traffic cone" in config.PRIORITY_LABELS
    print("classes prioritaires présentes : OK")

    print("\n=== 4. Config nouvelles classes ===")
    for cls in ["Bike", "Dustbin", "Manhole", "Traffic Cone", "Stairs"]:
        key = cls.lower()
        assert key in config.KNOWN_HEIGHTS_M or key.replace(" ", "") in {
            k.replace(" ", "") for k in config.KNOWN_HEIGHTS_M
        }, cls
        fr = config.LABELS_FR.get(key)
        assert fr, f"nom français manquant pour {cls}"
        print(f"  {cls} -> {fr} ({config.KNOWN_HEIGHTS_M.get(key, '?')} m)")

    print("\nTout est OK.")


if __name__ == "__main__":
    main()
