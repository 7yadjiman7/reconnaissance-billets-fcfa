"""Prepare l'archive a envoyer sur Google Colab: data_colab.zip a la racine du projet.

Contenu: billets-fcfa/data/ (propre/, augmente/train et val, decoupage.csv, sources.csv).
Avec --avec_code: aussi le code (utile tant que le depot n'est pas sur GitHub).
Jamais inclus: data/brut/ (inutile pour l'entrainement), .venv/, .git/, modeles.
L'archive contient des images de sites tiers et des photos personnelles: ne pas la publier.
"""

import argparse
import csv
import zipfile
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
FICHIERS_CODE = ["entrainer.py", "evaluer.py", "predire.py", "app.py", "requirements.txt"]
DOSSIERS_CODE = ["src", "scripts", "notebooks"]


def fichiers_donnees():
    """Liste des fichiers de donnees utiles a l'entrainement et a l'evaluation."""
    fichiers = [RACINE / "data" / "decoupage.csv", RACINE / "data" / "sources.csv"]
    with open(RACINE / "data" / "decoupage.csv", encoding="utf-8", newline="") as f:
        fichiers += [RACINE / l["chemin"] for l in csv.DictReader(f)]
    fichiers.append(RACINE / "data" / "propre" / "manifeste.csv")
    return sorted(set(fichiers))


def fichiers_code():
    """Liste des fichiers de code (sans caches Python)."""
    fichiers = [RACINE / nom for nom in FICHIERS_CODE]
    for dossier in DOSSIERS_CODE:
        fichiers += [p for p in (RACINE / dossier).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    return fichiers


def main():
    """Ecrit data_colab.zip et affiche son contenu resume."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--avec_code", action="store_true")
    parser.add_argument("--sortie", default="data_colab.zip")
    args = parser.parse_args()

    fichiers = fichiers_donnees() + (fichiers_code() if args.avec_code else [])
    manquants = [f for f in fichiers if not f.exists()]
    if manquants:
        raise SystemExit(f"{len(manquants)} fichiers manquants, ex. {manquants[0]}: relancer augmenter.py")
    chemin_zip = RACINE / args.sortie
    # ZIP_STORED: les JPEG sont deja compresses, recompresser ne ferait que ralentir
    with zipfile.ZipFile(chemin_zip, "w", compression=zipfile.ZIP_STORED) as archive:
        for fichier in fichiers:
            archive.write(fichier, Path("billets-fcfa") / fichier.relative_to(RACINE))
    taille = chemin_zip.stat().st_size / 1e6
    print(f"{chemin_zip.name}: {len(fichiers)} fichiers, {taille:.0f} Mo (code inclus: {args.avec_code})")


if __name__ == "__main__":
    main()
