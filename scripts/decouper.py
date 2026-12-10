"""Decoupage train / validation / test des images ORIGINALES nettoyees (avant augmentation).

Les images qui viennent de la meme image brute (ex. recto et verso d'un meme scan,
deux billets d'une meme photo) forment un "groupe" et restent dans le meme ensemble :
sinon le meme decor ou le meme billet se retrouverait en train et en test.
Ecrit data/decoupage.csv (lignes augmentee = non ; augmenter.py ajoute les variantes).
"""

import argparse
import csv
import random
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
CLASSES = ["500", "1000", "2000", "5000", "10000", "pas_de_billet"]
COLONNES = ["chemin", "original", "classe", "type", "ensemble", "augmentee"]


def lire_infos_billets(chemin_sources):
    """Renvoie {fichier: (type, groupe)} pour les billets gardes de sources.csv."""
    infos = {}
    with open(chemin_sources, encoding="utf-8", newline="") as f:
        for ligne in csv.DictReader(f):
            if ligne["garder"] == "oui":
                infos[ligne["fichier"]] = (ligne["type"], ligne["source_brute"])
    return infos


def construire_groupes(classe, dossier_propre, infos):
    """Liste des groupes d'une classe: chaque groupe = liste de (chemin, type)."""
    groupes = {}
    for chemin in sorted((dossier_propre / classe).glob("*.jpg")):
        if classe == "pas_de_billet":
            # les fonds provisoires sont marques "synthetique", les vraies photos "photo_reelle"
            type_image = "synthetique" if chemin.name.startswith("prov") else "photo_reelle"
            groupe = chemin.name
        else:
            type_image, groupe = infos[chemin.name]
        groupes.setdefault(groupe, []).append((chemin, type_image))
    return list(groupes.values())


def nombre_voulu(classe, total):
    """Nombre d'images voulues en test et en validation pour une classe."""
    if classe == "pas_de_billet":
        return 6, 4
    return (3 if total >= 9 else 2), 1


def prendre(groupes, minimum):
    """Retire des groupes de la liste jusqu'a avoir au moins `minimum` images."""
    choisis = []
    while groupes and sum(len(g) for g in choisis) < minimum:
        choisis.append(groupes.pop(0))
    return choisis


def decouper_classe(groupes, classe, generateur):
    """Repartit les groupes d'une classe en test, val et train."""
    total = sum(len(g) for g in groupes)
    n_test, n_val = nombre_voulu(classe, total)
    generateur.shuffle(groupes)
    # Test: d'abord les groupes contenant une photo reelle (les plus proches de la demo),
    # puis les plus petits groupes pour ne pas depasser le nombre voulu.
    groupes.sort(key=lambda g: (not any(t == "photo_reelle" for _, t in g), len(g)))
    test = prendre(groupes, n_test)
    # Validation: les plus petits groupes restants (ordre deja melange).
    groupes.sort(key=len)
    val = prendre(groupes, n_val)
    return {"test": test, "val": val, "train": groupes}


def main():
    """Decoupe toutes les classes avec la graine 42 et ecrit data/decoupage.csv."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--propre", default="data/propre")
    parser.add_argument("--sources", default="data/sources.csv")
    parser.add_argument("--sortie", default="data/decoupage.csv")
    parser.add_argument("--graine", type=int, default=42)
    args = parser.parse_args()

    generateur = random.Random(args.graine)
    infos = lire_infos_billets(RACINE / args.sources)
    lignes = []
    for classe in CLASSES:
        groupes = construire_groupes(classe, RACINE / args.propre, infos)
        for ensemble, liste in decouper_classe(groupes, classe, generateur).items():
            for groupe in liste:
                for chemin, type_image in groupe:
                    relatif = chemin.relative_to(RACINE).as_posix()
                    lignes.append([relatif, relatif, classe, type_image, ensemble, "non"])

    with open(RACINE / args.sortie, "w", encoding="utf-8", newline="") as f:
        ecrivain = csv.writer(f)
        ecrivain.writerow(COLONNES)
        ecrivain.writerows(lignes)
    print(f"{len(lignes)} originaux ecrits dans {args.sortie}")


if __name__ == "__main__":
    main()
