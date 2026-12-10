"""Detection des doublons par hachage perceptuel (phash).

Compare toutes les paires d'images d'un dossier (par defaut data/propre) et
signale celles dont la distance de Hamming entre hachages est <= au seuil (6).
Le script ne supprime rien : la decision (garder = non dans data/sources.csv)
est prise a la main apres avoir regarde les paires.
"""

import argparse
import csv
import itertools
import sys
from pathlib import Path

import imagehash

RACINE = Path(__file__).resolve().parent.parent
sys.path.append(str(RACINE))

from src.pretraitement import charger_image  # noqa: E402

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def calculer_hachages(dossier):
    """Renvoie un dictionnaire {chemin relatif: phash} pour toutes les images du dossier."""
    hachages = {}
    for chemin in sorted(dossier.rglob("*")):
        if chemin.suffix.lower() in EXTENSIONS:
            # phash: l'image est reduite a 32x32 en gris, on prend sa transformee en
            # cosinus (DCT) et on garde les basses frequences sous forme de 64 bits.
            # Deux versions de la meme image (taille ou compression differente)
            # donnent presque les memes 64 bits.
            hachages[str(chemin.relative_to(dossier))] = imagehash.phash(charger_image(chemin))
    return hachages


def trouver_paires(hachages, seuil):
    """Liste des paires (image_a, image_b, distance) dont la distance est <= seuil."""
    paires = []
    for (a, hash_a), (b, hash_b) in itertools.combinations(hachages.items(), 2):
        distance = hash_a - hash_b  # nombre de bits differents (distance de Hamming)
        if distance <= seuil:
            paires.append((a, b, distance))
    return paires


def main():
    """Calcule les hachages, affiche et enregistre les paires suspectes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dossier", default="data/propre")
    parser.add_argument("--seuil", type=int, default=6)
    parser.add_argument("--sortie", default="resultats/doublons.csv")
    args = parser.parse_args()

    hachages = calculer_hachages(RACINE / args.dossier)
    paires = trouver_paires(hachages, args.seuil)
    print(f"{len(hachages)} images comparees, {len(paires)} paire(s) avec distance <= {args.seuil}")
    for a, b, distance in paires:
        print(f"  {a}  <->  {b}  (distance {distance})")

    chemin_sortie = RACINE / args.sortie
    chemin_sortie.parent.mkdir(parents=True, exist_ok=True)
    with open(chemin_sortie, "w", encoding="utf-8", newline="") as f:
        ecrivain = csv.writer(f)
        ecrivain.writerow(["image_a", "image_b", "distance"])
        ecrivain.writerows(paires)


if __name__ == "__main__":
    main()
