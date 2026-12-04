"""Dégradations d'image réalistes (flou, bruit, faible luminosité...).
Toutes les fonctions prennent et renvoient une image BGR uint8 (OpenCV)."""
import cv2
import numpy as np


def gaussian_blur(img, sigma):
    if sigma <= 0:
        return img
    k = int(2 * round(3 * sigma) + 1)
    return cv2.GaussianBlur(img, (k, k), sigma)


def motion_blur(img, ksize=9, angle=0.0):
    """Flou de mouvement (l'utilisateur marche / la caméra bouge)."""
    ksize = max(3, int(ksize) | 1)
    kernel = np.zeros((ksize, ksize), np.float32)
    kernel[ksize // 2, :] = 1.0
    c = (ksize - 1) / 2.0
    M = cv2.getRotationMatrix2D((c, c), angle, 1.0)
    kernel = cv2.warpAffine(kernel, M, (ksize, ksize))
    kernel /= max(kernel.sum(), 1e-6)
    return cv2.filter2D(img, -1, kernel)


def gaussian_noise(img, sigma=15.0, seed=None):
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float32) + rng.normal(0.0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def low_light(img, factor=0.4, gamma=1.5):
    f = (img.astype(np.float32) / 255.0) ** gamma * factor
    return np.clip(f * 255.0, 0, 255).astype(np.uint8)


def jpeg_compress(img, quality=20):
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else img


def random_degradation(img, rng):
    """Applique une dégradation aléatoire douce (pour l'augmentation des données)."""
    choice = rng.integers(0, 5)
    if choice == 0:
        return gaussian_blur(img, float(rng.uniform(0.5, 3.0)))
    if choice == 1:
        return motion_blur(img, int(rng.integers(5, 16)), float(rng.uniform(0, 180)))
    if choice == 2:
        return gaussian_noise(img, float(rng.uniform(5, 25)), seed=int(rng.integers(1 << 30)))
    if choice == 3:
        return low_light(img, float(rng.uniform(0.35, 0.8)), 1.3)
    return jpeg_compress(img, int(rng.integers(15, 50)))
