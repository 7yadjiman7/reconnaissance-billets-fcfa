"""Fonctions d'augmentation hors ligne: fabriquent des "photos de telephone" plausibles.

Utilisees par scripts/augmenter.py (train et validation) et par evaluer.py
(test augmente, avec une autre graine). Pas de modele generatif: uniquement
de la geometrie (rotation, perspective, collage) et du traitement d'image.
"""

import io

import albumentations as A
import cv2
import numpy as np
from PIL import Image

# Taille des images produites (format portrait ou paysage d'une photo de telephone)
GRAND_COTE, PETIT_COTE = 400, 300

# Quelques teintes de peau (RGB) pour simuler un doigt sur le bord de la photo
TEINTES_PEAU = [(224, 172, 140), (198, 134, 96), (141, 85, 56), (101, 60, 38), (70, 42, 28)]


# ---------------------------------------------------------------- outils de base

def taille_canevas(rng):
    """Choisit au hasard une photo portrait (60 %) ou paysage (40 %). Renvoie (largeur, hauteur)."""
    if rng.random() < 0.6:
        return PETIT_COTE, GRAND_COTE
    return GRAND_COTE, PETIT_COTE


def recadrer_aleatoire(image, largeur, hauteur, rng, zoom_min=0.6):
    """Prend une zone aleatoire de l'image (60 a 100 % du cote) et la met a la taille voulue."""
    l, h = image.size
    ratio = largeur / hauteur
    # plus grande zone de bon format contenue dans l'image, puis zoom aleatoire
    zone_l = min(l, h * ratio) * rng.uniform(zoom_min, 1.0)
    zone_h = zone_l / ratio
    x0 = rng.uniform(0, l - zone_l)
    y0 = rng.uniform(0, h - zone_h)
    zone = image.crop((int(x0), int(y0), int(x0 + zone_l), int(y0 + zone_h)))
    return zone.resize((largeur, hauteur), Image.BICUBIC)


def coller(fond, motif, x, y):
    """Colle un motif RGBA (float 0-255) sur un fond RGB a la position (x, y), en debordant si besoin."""
    h_fond, l_fond = fond.shape[:2]
    h, l = motif.shape[:2]
    # partie du motif qui tombe dans le fond (le reste est hors champ)
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + l, l_fond), min(y + h, h_fond)
    if x0 >= x1 or y0 >= y1:
        return fond
    morceau = motif[y0 - y:y1 - y, x0 - x:x1 - x]
    alpha = morceau[..., 3:4] / 255.0
    fond[y0:y1, x0:x1] = alpha * morceau[..., :3] + (1 - alpha) * fond[y0:y1, x0:x1]
    return fond


# ---------------------------------------------------------------- usure du billet

def user_billet(billet, rng):
    """Simule un billet use: desaturation, teinte jaunatre, taches, pli et papier froisse."""
    tableau = np.asarray(billet, dtype=np.float32)
    h, l = tableau.shape[:2]
    gris = tableau.mean(axis=2, keepdims=True)
    tableau = tableau + rng.uniform(0.1, 0.4) * (gris - tableau)  # desaturation
    teinte = np.array([1.0, rng.uniform(0.9, 0.98), rng.uniform(0.7, 0.9)])
    tableau = tableau * (1 + rng.uniform(0.3, 1.0) * (teinte - 1))  # jaunit / brunit
    # texture de papier froisse: variations douces d'eclairage
    froisse = cv2.GaussianBlur(rng.normal(0, 1, (h, l)).astype(np.float32), (0, 0), max(l, h) / 30)
    froisse = froisse / (np.abs(froisse).max() + 1e-6)
    tableau = tableau * (1 + 0.15 * froisse[..., None])
    # taches brunes
    masque = np.zeros((h, l), dtype=np.float32)
    for _ in range(int(rng.integers(0, 4))):
        centre = (int(rng.integers(0, l)), int(rng.integers(0, h)))
        axes = (int(rng.integers(3, max(4, l // 8))), int(rng.integers(3, max(4, h // 8))))
        cv2.ellipse(masque, centre, axes, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
    masque = cv2.GaussianBlur(masque, (0, 0), 3)[..., None]
    tableau = tableau * (1 - 0.35 * masque) + np.array([90, 70, 40]) * 0.35 * masque
    # ligne de pli (plus sombre) verticale ou horizontale
    if rng.random() < 0.6:
        pli = np.zeros((h, l), dtype=np.float32)
        if rng.random() < 0.5:
            x = int(rng.uniform(0.3, 0.7) * l)
            pli[:, max(0, x - 1):x + 1] = 1
        else:
            y = int(rng.uniform(0.3, 0.7) * h)
            pli[max(0, y - 1):y + 1, :] = 1
        pli = cv2.GaussianBlur(pli, (0, 0), 1.5)
        tableau = tableau * (1 - 0.4 * pli[..., None] / (pli.max() + 1e-6))
    return Image.fromarray(np.clip(tableau, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------- geometrie

def deformer_perspective(motif, rng, force=0.12):
    """Applique une perspective aleatoire a un motif RGBA (numpy uint8) et renvoie le resultat."""
    h, l = motif.shape[:2]
    coins = np.float32([[0, 0], [l, 0], [l, h], [0, h]])
    decalage = rng.uniform(-force, force, size=(4, 2)) * np.array([l, h])
    nouveaux = (coins + decalage).astype(np.float32)
    nouveaux -= nouveaux.min(axis=0)  # ramene le motif dans le cadre
    l2, h2 = [int(v) + 1 for v in nouveaux.max(axis=0)]
    matrice = cv2.getPerspectiveTransform(coins, nouveaux)
    return cv2.warpPerspective(motif, matrice, (l2, h2), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def composer_sur_fond(billet, fond, rng):
    """Colle un billet scanne (avec rotation, perspective, ombre) sur une photo de fond."""
    largeur, hauteur = taille_canevas(rng)
    canevas = np.asarray(recadrer_aleatoire(fond, largeur, hauteur, rng), dtype=np.float32).copy()

    motif = billet.convert("RGBA").rotate(rng.uniform(0, 360), expand=True, resample=Image.BICUBIC)
    motif = deformer_perspective(np.asarray(motif), rng)
    # echelle: le billet occupe 30 a 90 % de la largeur ou de la hauteur de l'image
    # racine carree: tirage biaise vers les grands billets (les photos de demo sont cadrees serre)
    part = 0.3 + 0.6 * np.sqrt(rng.random())
    echelle = min(part * largeur / motif.shape[1], part * hauteur / motif.shape[0])
    motif = cv2.resize(motif, None, fx=echelle, fy=echelle, interpolation=cv2.INTER_AREA)
    motif = motif.astype(np.float32)
    h, l = motif.shape[:2]
    # position: jusqu'a 20 % du billet peut sortir du cadre
    x = int(rng.uniform(-0.2 * l, max(-0.2 * l + 1, largeur - 0.8 * l)))
    y = int(rng.uniform(-0.2 * h, max(-0.2 * h + 1, hauteur - 0.8 * h)))

    # ombre portee legere: silhouette floue et decalee qui assombrit le fond
    ombre = np.zeros_like(motif)
    ombre[..., 3] = cv2.GaussianBlur(motif[..., 3], (0, 0), max(2, l / 40)) * rng.uniform(0.2, 0.45)
    decalage = int(rng.uniform(0.01, 0.04) * l)
    canevas = coller(canevas, ombre, x + decalage, y + decalage)
    return coller(canevas, motif, x, y)


def transformer_photo(photo, rng):
    """Garde le decor d'une photo reelle: rotation (quart de tour + petit angle), recadrage."""
    tableau = np.asarray(photo)
    tableau = np.rot90(tableau, k=int(rng.integers(0, 4))).copy()  # rotation, pas un miroir
    h, l = tableau.shape[:2]
    matrice = cv2.getRotationMatrix2D((l / 2, h / 2), rng.uniform(-25, 25), 1.0)
    # BORDER_REPLICATE prolonge les bords (pas de coins noirs, et pas de reflet miroir)
    tableau = cv2.warpAffine(tableau, matrice, (l, h), borderMode=cv2.BORDER_REPLICATE)
    tableau = deformer_perspective(np.dstack([tableau, np.full((h, l), 255, np.uint8)]), rng, 0.06)
    image = Image.fromarray(tableau[..., :3])
    largeur, hauteur = taille_canevas(rng)
    return np.asarray(recadrer_aleatoire(image, largeur, hauteur, rng, zoom_min=0.7), dtype=np.float32).copy()


# ---------------------------------------------------------------- eclairage et capteur

def changer_eclairage(tableau, rng):
    """Temperature de couleur, degrade d'ombre et reflet de flash."""
    h, l = tableau.shape[:2]
    if rng.random() < 0.6:  # lampe chaude (plus de rouge) ou neon froid (plus de bleu)
        force = rng.uniform(0.03, 0.15)
        if rng.random() < 0.5:
            tableau = tableau * np.array([1 + force, 1, 1 - force])
        else:
            tableau = tableau * np.array([1 - force, 1, 1 + force])
    if rng.random() < 0.4:  # degrade d'ombre dans une direction aleatoire
        angle = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:h, 0:l]
        projection = (xx * np.cos(angle) + yy * np.sin(angle))
        projection = (projection - projection.min()) / (projection.max() - projection.min() + 1e-6)
        tableau = tableau * (1 - rng.uniform(0.2, 0.55) * projection[..., None])
    if rng.random() < 0.25:  # tache surexposee (reflet de flash)
        cx, cy = rng.uniform(0.2, 0.8) * l, rng.uniform(0.2, 0.8) * h
        rayon = rng.uniform(0.05, 0.15) * max(l, h)
        yy, xx = np.mgrid[0:h, 0:l]
        tache = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rayon ** 2))
        tableau = tableau + rng.uniform(40, 110) * tache[..., None]
    return np.clip(tableau, 0, 255)


def ajouter_doigt(tableau, rng):
    """Dessine une forme couleur peau qui entre par un bord (doigt qui tient le billet)."""
    h, l = tableau.shape[:2]
    masque = np.zeros((h, l), dtype=np.float32)
    bord = int(rng.integers(0, 4))
    largeur_doigt = int(rng.uniform(0.08, 0.15) * min(l, h))
    longueur = int(rng.uniform(0.15, 0.3) * max(l, h))
    position = rng.uniform(0.2, 0.8)
    if bord == 0:
        centre, axes = (int(position * l), h), (largeur_doigt, longueur)
    elif bord == 1:
        centre, axes = (int(position * l), 0), (largeur_doigt, longueur)
    elif bord == 2:
        centre, axes = (0, int(position * h)), (longueur, largeur_doigt)
    else:
        centre, axes = (l, int(position * h)), (longueur, largeur_doigt)
    cv2.ellipse(masque, centre, axes, 0, 0, 360, 1.0, -1)
    masque = cv2.GaussianBlur(masque, (0, 0), 3)[..., None]
    peau = np.array(TEINTES_PEAU[int(rng.integers(0, len(TEINTES_PEAU)))], dtype=np.float32)
    return tableau * (1 - masque) + peau * masque


def creer_degradations(graine):
    """Pipeline albumentations: luminosite, contraste, saturation, flou de mise au point ou de bouge."""
    return A.Compose([
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.8),
        A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=30, val_shift_limit=0, p=0.6),
        A.OneOf([A.MotionBlur(blur_limit=(3, 9)), A.GaussianBlur(blur_limit=(3, 7))], p=0.5),
    ], seed=graine)


def simuler_capteur(tableau, rng, degradations):
    """Applique les degradations albumentations, du bruit de capteur puis une compression JPEG."""
    image = degradations(image=tableau.astype(np.uint8))["image"].astype(np.float32)
    if rng.random() < 0.5:
        image = image + rng.normal(0, rng.uniform(2, 10), image.shape)
    image = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8))
    tampon = io.BytesIO()
    image.save(tampon, format="JPEG", quality=int(rng.integers(40, 96)))
    tampon.seek(0)
    return Image.open(tampon).convert("RGB")


# ---------------------------------------------------------------- fonctions principales

def augmenter_billet(image, type_image, fonds, rng, degradations):
    """Fabrique une variante d'une image de billet (scan colle sur un fond, ou photo reelle)."""
    if rng.random() < 0.4:
        image = user_billet(image, rng)
    if type_image == "scan":
        fond = fonds[int(rng.integers(0, len(fonds)))]
        tableau = composer_sur_fond(image, fond, rng)
    else:
        tableau = transformer_photo(image, rng)
    tableau = changer_eclairage(tableau, rng)
    if rng.random() < 0.15:
        tableau = ajouter_doigt(tableau, rng)
    return simuler_capteur(tableau, rng, degradations)


def augmenter_fond(image, rng, degradations):
    """Variante simple d'une photo sans billet: recadrage, rotation, couleur, flou, doigt eventuel."""
    tableau = transformer_photo(image, rng)
    tableau = changer_eclairage(tableau, rng)
    if rng.random() < 0.3:
        tableau = ajouter_doigt(tableau, rng)
    return simuler_capteur(tableau, rng, degradations)
