"""Reconnaissance d'un billet FCFA (BCEAO) sur une photo.

Utilisation:
    python predire.py photo.jpg
    python predire.py photo.jpg --details      (affiche aussi les probabilites)
    python predire.py photo.jpg --sans-tta     (une seule passe, sans les 4 rotations)

Par defaut, la TTA est active: moyenne des probabilites sur l'image tournee de 0, 90, 180
et 270 degres. Sur le test principal elle donne 89,5 % de bonnes reponses contre 84,2 % sans.
"""

import argparse
from pathlib import Path

import torch

from src.decision import calculer_probabilites, decider
from src.modeles import charger_modele
from src.pretraitement import charger_image, image_vers_tenseur

RACINE = Path(__file__).resolve().parent
MODELE_PAR_DEFAUT = RACINE / "modele" / "mobilenet_billets.pt"


def probabilites_image(modele, image, tta=False):
    """Probabilites des classes pour une image PIL (TTA: moyenne sur 0, 90, 180, 270 degres)."""
    angles = [0, 90, 180, 270] if tta else [0]
    tenseurs = torch.cat([image_vers_tenseur(image.rotate(a, expand=True)) for a in angles])
    return calculer_probabilites(modele, tenseurs).mean(axis=0)


def predire(image, modele, classes, seuil, tta=True):
    """Fonction commune a predire.py et app.py: renvoie (message, {classe: probabilite})."""
    probabilites = probabilites_image(modele, image, tta)
    message = decider(probabilites, classes, seuil)
    return message, {classe: float(p) for classe, p in zip(classes, probabilites)}


def main():
    """Lit la photo donnee en argument et affiche la reponse."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photo", help="chemin de la photo (jpg, png...)")
    parser.add_argument("--details", action="store_true", help="affiche les probabilites des classes")
    parser.add_argument("--sans-tta", dest="sans_tta", action="store_true",
                        help="desactive la moyenne sur 4 rotations (plus rapide)")
    parser.add_argument("--modele", default=str(MODELE_PAR_DEFAUT))
    args = parser.parse_args()

    modele, classes, seuil = charger_modele(args.modele)
    message, probabilites = predire(charger_image(args.photo), modele, classes, seuil, not args.sans_tta)
    print(message)
    if args.details:
        print(f"\nSeuil de confiance: {seuil:.2f}")
        for classe, p in sorted(probabilites.items(), key=lambda kv: -kv[1]):
            barre = "#" * int(round(p * 40))
            print(f"  {classe:>14} : {p:6.1%}  {barre}")


if __name__ == "__main__":
    main()
