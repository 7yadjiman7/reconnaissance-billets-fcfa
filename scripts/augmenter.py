"""Augmentation hors ligne: genere des variantes sur disque pour train et validation.

Les originaux du test ne sont JAMAIS utilises ici. Les fonds de collage d'un ensemble
sont les photos pas_de_billet du meme ensemble (pas de fuite entre train et val).
Sortie: data/augmente/<ensemble>/<classe>/ et lignes ajoutees a data/decoupage.csv.
"""

import argparse
import math
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

RACINE = Path(__file__).resolve().parent.parent
sys.path.append(str(RACINE))

from src.augmentation import augmenter_billet, augmenter_fond, creer_degradations  # noqa: E402
from src.donnees import CLASSES, ecrire_decoupage, est_un_fond, lire_decoupage  # noqa: E402
from src.pretraitement import charger_image  # noqa: E402


def nombre_de_variantes(nb_originaux, n, cible):
    """Variantes par original: n, ou cible / nb_originaux si une cible par classe est donnee."""
    if cible > 0:
        return max(1, math.ceil(cible / nb_originaux))
    return n


def augmenter_ensemble(originaux, ensemble, n, cible, rng, degradations):
    """Genere les variantes d'un ensemble (train ou val). Renvoie les nouvelles lignes."""
    # Fonds: uniquement les photos sans billet du meme ensemble, JAMAIS les billets etrangers
    # (sinon un billet BCEAO serait colle sur une image contenant deja un autre billet).
    fonds = [charger_image(RACINE / l["chemin"]) for l in originaux if est_un_fond(l)]
    nouvelles = []
    for classe in CLASSES:
        de_la_classe = [l for l in originaux if l["classe"] == classe]
        if not de_la_classe:
            continue
        variantes = nombre_de_variantes(len(de_la_classe), n, cible)
        dossier = RACINE / "data" / "augmente" / ensemble / classe
        dossier.mkdir(parents=True, exist_ok=True)
        for ligne in de_la_classe:
            image = charger_image(RACINE / ligne["chemin"])
            nom = Path(ligne["chemin"]).stem
            for numero in range(variantes):
                if est_un_fond(ligne):
                    variante = augmenter_fond(image, rng, degradations)
                else:  # billets BCEAO et billets etrangers: meme augmentation
                    variante = augmenter_billet(image, ligne["collage"] == "oui", fonds, rng, degradations)
                chemin = dossier / f"{nom}_aug{numero:03d}.jpg"
                variante.save(chemin, quality=92)
                nouvelles.append({**ligne, "chemin": chemin.relative_to(RACINE).as_posix(),
                                  "augmentee": "oui"})
        print(f"  {ensemble:>5} {classe:>14} : {len(de_la_classe)} originaux x {variantes} variantes")
    return nouvelles


def sauver_planche(lignes, chemin_sortie, par_classe=25, cote=100, graine=0):
    """Planche de controle: une ligne de 25 variantes tirees au hasard par classe."""
    rng = np.random.default_rng(graine)
    planche = Image.new("RGB", (par_classe * cote + 110, len(CLASSES) * cote), "white")
    dessin = ImageDraw.Draw(planche)
    for i, classe in enumerate(CLASSES):
        candidates = [l for l in lignes if l["classe"] == classe]
        choix = rng.choice(len(candidates), size=min(par_classe, len(candidates)), replace=False)
        dessin.text((5, i * cote + cote // 2), classe, fill="black")
        for j, k in enumerate(choix):
            image = Image.open(RACINE / candidates[k]["chemin"]).convert("RGB")
            image.thumbnail((cote - 4, cote - 4))
            planche.paste(image, (110 + j * cote, i * cote + 2))
    chemin_sortie.parent.mkdir(parents=True, exist_ok=True)
    planche.save(chemin_sortie)


def main():
    """Supprime les anciennes variantes, en genere de nouvelles et met a jour decoupage.csv."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=80, help="variantes par original (si --cible 0)")
    parser.add_argument("--cible", type=int, default=650, help="images de train visees par classe (0 = utiliser --n)")
    parser.add_argument("--cible_val", type=int, default=80, help="images de validation visees par classe")
    parser.add_argument("--decoupage", default="data/decoupage.csv")
    parser.add_argument("--graine", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.graine)
    degradations = creer_degradations(args.graine)
    chemin_csv = RACINE / args.decoupage
    originaux = [l for l in lire_decoupage(chemin_csv) if l["augmentee"] == "non"]
    shutil.rmtree(RACINE / "data" / "augmente", ignore_errors=True)

    train = augmenter_ensemble([l for l in originaux if l["ensemble"] == "train"], "train",
                               args.n, args.cible, rng, degradations)
    val = augmenter_ensemble([l for l in originaux if l["ensemble"] == "val"], "val",
                             args.n, args.cible_val, rng, degradations)
    ecrire_decoupage(chemin_csv, originaux + train + val)
    sauver_planche(train, RACINE / "resultats" / "exemples_augmentation.png")
    print(f"{len(train)} variantes train, {len(val)} variantes val. Planche: resultats/exemples_augmentation.png")


if __name__ == "__main__":
    main()
