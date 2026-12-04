"""Caractéristiques HOG + LBP + 68 points, reprises du notebook tp1_expressions_CLIP_corrige."""
import numpy as np
import cv2
import dlib
from PIL import Image
from skimage.feature import hog, local_binary_pattern
from sklearn.base import BaseEstimator, TransformerMixin


def _d(p, i, j):
    return float(np.linalg.norm(p[i] - p[j]))


def _angle(p, a, b, c):
    """Angle (en degrés) au sommet b entre les segments b->a et b->c."""
    v1, v2 = p[a] - p[b], p[c] - p[b]
    cosv = v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
    return float(np.degrees(np.arccos(np.clip(cosv, -1.0, 1.0))))


def _ear(p, idx):
    a, b, c, d, e, f = idx
    return (_d(p, b, f) + _d(p, c, e)) / (2 * _d(p, a, d) + 1e-12)


def normalize_shape(pts):
    """Centre sur le milieu des yeux, redresse la ligne des yeux, échelle = distance inter-oculaire."""
    pts = np.asarray(pts, dtype=float)
    eye_a, eye_b = pts[36:42].mean(axis=0), pts[42:48].mean(axis=0)
    v = eye_b - eye_a
    iod = np.linalg.norm(v)
    if iod < 1e-6:
        raise ValueError("Distance inter-oculaire nulle")
    theta = np.arctan2(v[1], v[0])
    c, s = np.cos(-theta), np.sin(-theta)
    R = np.array([[c, -s], [s, c]])
    return ((pts - (eye_a + eye_b) / 2) @ R.T) / iod


def geometric_features(pts):
    p = normalize_shape(pts)          # y vers le bas, comme dans l'image
    f = {}
    # --- Yeux
    f["yeux_EAR_G"] = _ear(p, [36, 37, 38, 39, 40, 41])
    f["yeux_EAR_D"] = _ear(p, [42, 43, 44, 45, 46, 47])
    f["yeux_largeur_G"] = _d(p, 36, 39)
    f["yeux_largeur_D"] = _d(p, 42, 45)
    # --- Sourcils : décalage vertical sourcil -> œil (positif si le sourcil est au-dessus)
    f["sourcils_int_G"] = p[39, 1] - p[21, 1]
    f["sourcils_mid_G"] = (p[37, 1] + p[38, 1]) / 2 - p[19, 1]
    f["sourcils_ext_G"] = p[36, 1] - p[17, 1]
    f["sourcils_int_D"] = p[42, 1] - p[22, 1]
    f["sourcils_mid_D"] = (p[43, 1] + p[44, 1]) / 2 - p[24, 1]
    f["sourcils_ext_D"] = p[45, 1] - p[26, 1]
    f["sourcils_pente_G"] = float(np.degrees(np.arctan2(p[21, 1] - p[17, 1], abs(p[21, 0] - p[17, 0]))))
    f["sourcils_pente_D"] = float(np.degrees(np.arctan2(p[22, 1] - p[26, 1], abs(p[22, 0] - p[26, 0]))))
    f["sourcils_arche_G"] = _angle(p, 17, 19, 21)
    f["sourcils_arche_D"] = _angle(p, 22, 24, 26)
    f["sourcils_ecart_int"] = _d(p, 21, 22)
    # --- Nez
    f["nez_largeur"] = _d(p, 31, 35)
    f["nez_longueur"] = _d(p, 27, 33)
    f["nez_levre"] = _d(p, 33, 51)
    # --- Bouche
    cy = (p[51, 1] + p[57, 1]) / 2
    f["bouche_largeur"] = _d(p, 48, 54)
    f["bouche_h_ext"] = _d(p, 51, 57)
    f["bouche_h_int"] = _d(p, 62, 66)
    f["bouche_MAR"] = (_d(p, 61, 67) + _d(p, 62, 66) + _d(p, 63, 65)) / (2 * _d(p, 60, 64) + 1e-12)
    f["bouche_ratio"] = f["bouche_h_ext"] / (f["bouche_largeur"] + 1e-12)
    f["bouche_elev_G"] = cy - p[48, 1]
    f["bouche_elev_D"] = cy - p[54, 1]
    f["bouche_angle_G"] = _angle(p, 49, 48, 59)
    f["bouche_angle_D"] = _angle(p, 53, 54, 55)
    f["bouche_menton"] = _d(p, 8, 57)
    f["bouche_nez_menton"] = _d(p, 33, 8)
    f["bouche_oeil_G"] = _d(p, 48, 36)
    f["bouche_oeil_D"] = _d(p, 54, 45)
    f["bouche_levre_sup"] = _d(p, 51, 62)
    f["bouche_levre_inf"] = _d(p, 57, 66)
    # --- Asymétrie (mépris = AU14 unilatéral)
    f["asym_coin"] = abs(f["bouche_elev_G"] - f["bouche_elev_D"])
    f["asym_sourcil"] = abs(f["sourcils_mid_G"] - f["sourcils_mid_D"])
    f["asym_oeil"] = abs(f["yeux_EAR_G"] - f["yeux_EAR_D"])
    return f


class BlockWeight(BaseEstimator, TransformerMixin):
    """Multiplie les colonnes d'indice >= start par w (après standardisation)."""
    def __init__(self, start=0, w=1.0):
        self.start, self.w = start, w
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        X[:, self.start:] *= self.w
        return X


UPSCALE = 4


def hog_lbp(gray):
    """gray : image du visage en niveaux de gris (uint8). HOG 8x8/12 sur 64x64, LBP 24/3 sur 128x128."""
    img = Image.fromarray(gray)
    a = np.asarray(img.resize((64, 64)), dtype=np.uint8)
    h = hog(a, block_norm="L2-Hys", orientations=12, pixels_per_cell=(8, 8), cells_per_block=(2, 2)).astype(np.float32)
    b = np.array(img.resize((128, 128)))
    lbp = local_binary_pattern(b, 24, 3, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=26, range=(0, 26), density=True)
    return np.hstack([h, hist])


def landmarks(gray, detector, predictor):
    big = cv2.resize(gray, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
    faces = detector(big, 0)
    if len(faces) == 0:
        faces = detector(big, 1)
    if len(faces) == 0:
        rect = dlib.rectangle(0, 0, big.shape[1] - 1, big.shape[0] - 1)
    else:
        rect = max(faces, key=lambda r: r.width() * r.height())
    shape = predictor(big, rect)
    return np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)], dtype=float) / UPSCALE


def full_features(gray, detector, predictor):
    pts = landmarks(gray, detector, predictor)
    geo = geometric_features(pts)
    return np.hstack([hog_lbp(gray), np.array(list(geo.values()))]), pts
