"""Lecture de data/decoupage.csv et Dataset PyTorch."""

import csv
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.pretraitement import charger_image

RACINE = Path(__file__).resolve().parent.parent
CLASSES = ["500", "1000", "2000", "5000", "10000", "pas_de_billet"]
# collage = oui: l'augmentation colle l'image sur un fond (scans de billets, billets etrangers scannes)
COLONNES = ["chemin", "original", "classe", "type", "ensemble", "augmentee", "collage"]
TYPES_FONDS = {"photo_telephone", "photo_web", "synthetique"}  # seules images utilisables comme fonds


def lire_decoupage(chemin_csv):
    """Renvoie la liste des lignes de decoupage.csv (dictionnaires)."""
    with open(chemin_csv, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def ecrire_decoupage(chemin_csv, lignes):
    """Ecrit la liste de lignes (dictionnaires) dans decoupage.csv."""
    with open(chemin_csv, "w", encoding="utf-8", newline="") as f:
        ecrivain = csv.DictWriter(f, fieldnames=COLONNES)
        ecrivain.writeheader()
        ecrivain.writerows(lignes)


def est_un_fond(ligne):
    """Vrai si l'original est une photo sans billet utilisable comme fond (pas un billet etranger)."""
    return ligne["classe"] == "pas_de_billet" and ligne["type"] in TYPES_FONDS


def selectionner(lignes, ensemble, augmentee=None):
    """Garde les lignes d'un ensemble (train, val, test), eventuellement filtrees sur augmentee."""
    choisies = [l for l in lignes if l["ensemble"] == ensemble]
    if augmentee is not None:
        choisies = [l for l in choisies if l["augmentee"] == augmentee]
    return choisies


def poids_des_classes(lignes):
    """Poids inversement proportionnels a l'effectif de chaque classe (moyenne = 1)."""
    effectifs = Counter(l["classe"] for l in lignes)
    poids = [len(lignes) / (len(CLASSES) * max(effectifs[c], 1)) for c in CLASSES]
    return torch.tensor(poids, dtype=torch.float32)


class DatasetBillets(Dataset):
    """Dataset qui charge les images listees et renvoie (tenseur, indice de classe)."""

    def __init__(self, lignes, transformation):
        """lignes: lignes de decoupage.csv ; transformation: pretraitement torchvision."""
        self.lignes = lignes
        self.transformation = transformation

    def __len__(self):
        """Nombre d'images."""
        return len(self.lignes)

    def __getitem__(self, indice):
        """Charge l'image numero `indice`, la transforme et renvoie aussi son etiquette."""
        ligne = self.lignes[indice]
        image = charger_image(RACINE / ligne["chemin"])
        etiquette = CLASSES.index(ligne["classe"])
        return self.transformation(image), etiquette
