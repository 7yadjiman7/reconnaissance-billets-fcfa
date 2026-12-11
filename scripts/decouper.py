"""Decoupage train / validation / test des images ORIGINALES nettoyees (avant augmentation).

Lit data/propre/manifeste.csv (ecrit par nettoyer.py). Les images issues de la meme image
brute (ex. recto et verso d'un meme scan) forment un "groupe" qui reste dans un seul ensemble:
sinon le meme decor ou le meme billet se retrouverait en train et en test.

Populations decoupees separement (graine 42):
- chaque billet BCEAO      : test 2 (3 si 9 images ou plus), priorite aux photos reelles ; val 1
- pas_de_billet, fonds     : test 6 dont jusqu'a 3 photos de telephone ; val 4 dont 1 photo de telephone
- pas_de_billet, autre_billet (billets etrangers, pieces) : test 2 (3 si 9 ou plus) ; val 2
Une image dont la colonne ensemble_force (sources.csv) est remplie va d'office dans cet ensemble
(avec tout son groupe) ; elle compte dans le quota de cet ensemble.
Ecrit data/decoupage.csv (lignes augmentee = non ; augmenter.py ajoute les variantes).
"""

import argparse
import csv
import random
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.append(str(RACINE))

from src.donnees import CLASSES, ecrire_decoupage  # noqa: E402

SANS_LIMITE = 10 ** 6


def lire_manifeste(chemin):
    """Lignes du manifeste ecrit par nettoyer.py."""
    with open(chemin, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def construire_groupes(lignes):
    """Regroupe les lignes qui viennent de la meme image brute. Renvoie une liste de groupes."""
    groupes = {}
    for ligne in lignes:
        groupes.setdefault(ligne["groupe"], []).append(ligne)
    return list(groupes.values())


def prendre(groupes, minimum, prioritaire, max_prioritaires):
    """Retire des groupes de la liste jusqu'a avoir `minimum` images.

    On prend d'abord des groupes `prioritaire` (au plus `max_prioritaires` images),
    puis on complete avec les autres groupes, dans l'ordre de la liste.
    """
    choisis, nb_prioritaires = [], 0
    for groupe in [g for g in groupes if prioritaire(g)]:
        if sum(len(g) for g in choisis) >= minimum or nb_prioritaires + len(groupe) > max_prioritaires:
            break
        choisis.append(groupe)
        nb_prioritaires += len(groupe)
    for groupe in [g for g in groupes if g not in choisis]:
        if sum(len(g) for g in choisis) >= minimum:
            break
        choisis.append(groupe)
    for groupe in choisis:
        groupes.remove(groupe)
    return choisis


def contient(type_image):
    """Fonction qui teste si un groupe contient une image du type donne."""
    return lambda groupe: any(l["type"] == type_image for l in groupe)


def ensemble_impose(groupe):
    """Ensemble impose par sources.csv pour ce groupe ('' si aucun)."""
    imposes = {l.get("ensemble_force", "") for l in groupe} - {""}
    if len(imposes) > 1:
        raise SystemExit(f"Ensembles contradictoires imposes dans un meme groupe: {imposes}")
    return imposes.pop() if imposes else ""


def decouper_population(groupes, regles, generateur):
    """Place les groupes imposes, melange les autres puis prend test, val, et laisse le reste en train."""
    n_test, prio_test, max_test, n_val, prio_val, max_val = regles
    imposes = {"test": [], "val": [], "train": []}
    for groupe in [g for g in groupes if ensemble_impose(g)]:
        imposes[ensemble_impose(groupe)].append(groupe)
        groupes.remove(groupe)
    deja_test = sum(len(g) for g in imposes["test"])
    deja_val = sum(len(g) for g in imposes["val"])
    generateur.shuffle(groupes)
    groupes.sort(key=len)  # les petits groupes d'abord: on depasse moins le nombre voulu
    test = imposes["test"] + prendre(groupes, n_test - deja_test, prio_test, max_test)
    val = imposes["val"] + prendre(groupes, n_val - deja_val, prio_val, max_val)
    return {"test": test, "val": val, "train": imposes["train"] + groupes}


def regles_population(classe, type_population, total):
    """(n_test, priorite test, max prioritaires test, n_val, priorite val, max prioritaires val)."""
    jamais = lambda groupe: False  # noqa: E731
    if classe != "pas_de_billet":
        return (3 if total >= 9 else 2), contient("photo_reelle"), SANS_LIMITE, 1, jamais, 0
    if type_population == "autre_billet":
        return (3 if total >= 9 else 2), jamais, 0, 2, jamais, 0
    return 6, contient("photo_telephone"), 3, 4, contient("photo_telephone"), 1


def main():
    """Decoupe chaque population et ecrit data/decoupage.csv."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifeste", default="data/propre/manifeste.csv")
    parser.add_argument("--sortie", default="data/decoupage.csv")
    parser.add_argument("--graine", type=int, default=42)
    args = parser.parse_args()

    generateur = random.Random(args.graine)
    manifeste = lire_manifeste(RACINE / args.manifeste)
    sortie = []
    for classe in CLASSES:
        de_la_classe = [l for l in manifeste if l["classe"] == classe]
        if classe == "pas_de_billet":
            populations = {"fonds": [l for l in de_la_classe if l["type"] != "autre_billet"],
                           "autre_billet": [l for l in de_la_classe if l["type"] == "autre_billet"]}
        else:
            populations = {"billets": de_la_classe}
        for type_population, lignes in populations.items():
            regles = regles_population(classe, type_population, len(lignes))
            repartition = decouper_population(construire_groupes(lignes), regles, generateur)
            for ensemble, groupes in repartition.items():
                for groupe in groupes:
                    for l in groupe:
                        chemin = f"data/propre/{classe}/{l['fichier']}"
                        sortie.append({"chemin": chemin, "original": chemin, "classe": classe,
                                       "type": l["type"], "ensemble": ensemble, "augmentee": "non",
                                       "collage": l["collage"]})

    ecrire_decoupage(RACINE / args.sortie, sortie)
    print(f"{len(sortie)} originaux ecrits dans {args.sortie}")


if __name__ == "__main__":
    main()
