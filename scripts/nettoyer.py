"""Nettoyage: produit data/propre/<classe>/ et data/propre/manifeste.csv a partir de data/brut/.

data/brut/ n'est jamais modifie. Toutes les decisions sont dans data/sources.csv:
image brute d'origine, classe, type, boite de recadrage (x0 y0 x1 y1, vide = image entiere),
garder (oui/non), collage (oui = l'augmentation colle l'image sur un fond) et
ensemble_force (vide, ou train/val/test pour imposer l'ensemble d'une image au decoupage).

- Billets et billets etrangers (type autre_billet): uniquement les lignes de sources.csv.
- Photos a la racine de data/brut/pas_de_billet/ sans ligne dans sources.csv: copiees
  automatiquement (ce sont les fonds). Type photo_telephone si l'EXIF indique un appareil
  (marque ou modele), sinon photo_web.
- Une image de autres_billets/ absente de sources.csv est ignoree et signalee (a examiner).
"""

import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

from PIL import Image

RACINE = Path(__file__).resolve().parent.parent
sys.path.append(str(RACINE))

from src.pretraitement import charger_image  # noqa: E402

CLASSES = ["500", "1000", "2000", "5000", "10000", "pas_de_billet"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MIN_FONDS = 20
TAILLE_MAX_FOND = 1024  # cote max des photos pas_de_billet, pour limiter le disque
COLONNES_MANIFESTE = ["fichier", "classe", "type", "groupe", "collage", "ensemble_force"]
EXIF_MARQUE, EXIF_MODELE = 271, 272  # numeros des balises EXIF "Make" et "Model"


def lire_sources(chemin_csv):
    """Lit data/sources.csv et renvoie la liste des lignes (dictionnaires)."""
    with open(chemin_csv, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def lister_images(dossier):
    """Liste triee des fichiers image d'un dossier (sans les sous-dossiers)."""
    if not dossier.exists():
        return []
    return sorted(p for p in dossier.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)


def nom_propre(prefixe, chemin):
    """'images (14).jpg' -> 'pdb_images_14.jpg' (nom stable, sans espace ni parenthese)."""
    morceau = re.sub(r"[^0-9a-zA-Z]+", "_", chemin.stem).strip("_")
    return f"{prefixe}_{morceau}.jpg"


def vient_d_un_telephone(chemin):
    """Vrai si l'EXIF de l'image contient la marque ou le modele d'un appareil photo."""
    exif = Image.open(chemin).getexif()
    return bool(exif.get(EXIF_MARQUE) or exif.get(EXIF_MODELE))


def enregistrer(image, dossier_propre, classe, fichier):
    """Enregistre une image propre dans data/propre/<classe>/."""
    dossier = dossier_propre / classe
    dossier.mkdir(parents=True, exist_ok=True)
    image.save(dossier / fichier, quality=95)


def appliquer_sources(lignes, dossier_brut, dossier_propre):
    """Applique les decisions de sources.csv. Renvoie les lignes du manifeste."""
    manifeste = []
    for ligne in lignes:
        if ligne["garder"] != "oui":
            print(f"  exclue : {ligne['source_brute']} ({ligne['remarque']})")
            continue
        image = charger_image(dossier_brut / ligne["source_brute"])
        if ligne["boite"].strip():
            x0, y0, x1, y1 = [int(v) for v in ligne["boite"].split()]
            image = image.crop((x0, y0, x1, y1))
        image.thumbnail((TAILLE_MAX_FOND, TAILLE_MAX_FOND))
        enregistrer(image, dossier_propre, ligne["classe"], ligne["fichier"])
        manifeste.append({"fichier": ligne["fichier"], "classe": ligne["classe"], "type": ligne["type"],
                          "groupe": ligne["source_brute"], "collage": ligne["collage"],
                          "ensemble_force": ligne.get("ensemble_force", "")})
    return manifeste


def ajouter_fonds(deja_traites, dossier_brut, dossier_propre):
    """Copie les photos sans billet de la racine de pas_de_billet/ non decrites dans sources.csv."""
    manifeste = []
    for chemin in lister_images(dossier_brut / "pas_de_billet"):
        relatif = chemin.relative_to(dossier_brut).as_posix()
        if relatif in deja_traites:
            continue
        type_image = "photo_telephone" if vient_d_un_telephone(chemin) else "photo_web"
        image = charger_image(chemin)  # exif_transpose: la photo est remise a l'endroit
        image.thumbnail((TAILLE_MAX_FOND, TAILLE_MAX_FOND))
        fichier = nom_propre("pdb", chemin)
        enregistrer(image, dossier_propre, "pas_de_billet", fichier)
        manifeste.append({"fichier": fichier, "classe": "pas_de_billet", "type": type_image,
                          "groupe": relatif, "collage": "non", "ensemble_force": ""})
    return manifeste


def ajouter_fonds_provisoires(dossier_brut, dossier_propre):
    """Fonds synthetiques provisoires (scripts/fonds_provisoires.py), si les vraies photos manquent."""
    manifeste = []
    for chemin in lister_images(dossier_brut / "pas_de_billet_provisoire"):
        fichier = nom_propre("prov", chemin)
        enregistrer(charger_image(chemin), dossier_propre, "pas_de_billet", fichier)
        manifeste.append({"fichier": fichier, "classe": "pas_de_billet", "type": "synthetique",
                          "groupe": fichier, "collage": "non", "ensemble_force": ""})
    return manifeste


def signaler_non_repertories(deja_traites, dossier_brut):
    """Affiche les images de autres_billets/ qui n'ont pas de ligne dans sources.csv."""
    for chemin in lister_images(dossier_brut / "pas_de_billet" / "autres_billets"):
        if chemin.relative_to(dossier_brut).as_posix() not in deja_traites:
            print(f"  NON REPERTORIEE (ignoree, a decrire dans sources.csv) : {chemin.name}")


def main():
    """Point d'entree: nettoie toutes les classes, ecrit le manifeste, affiche les effectifs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brut", default="data/brut")
    parser.add_argument("--propre", default="data/propre")
    parser.add_argument("--sources", default="data/sources.csv")
    args = parser.parse_args()

    dossier_brut, dossier_propre = RACINE / args.brut, RACINE / args.propre
    shutil.rmtree(dossier_propre, ignore_errors=True)  # data/propre est entierement regenere

    sources = lire_sources(RACINE / args.sources)
    deja_traites = {l["source_brute"] for l in sources}
    manifeste = appliquer_sources(sources, dossier_brut, dossier_propre)
    fonds = ajouter_fonds(deja_traites, dossier_brut, dossier_propre)
    fonds += [m for m in manifeste if m["classe"] == "pas_de_billet" and m["type"] != "autre_billet"]
    if len(fonds) < MIN_FONDS:
        print(f"  ATTENTION : seulement {len(fonds)} vraies photos sans billet: ajout des fonds PROVISOIRES.")
        manifeste += ajouter_fonds_provisoires(dossier_brut, dossier_propre)
    manifeste += [f for f in fonds if f not in manifeste]
    signaler_non_repertories(deja_traites, dossier_brut)

    with open(dossier_propre / "manifeste.csv", "w", encoding="utf-8", newline="") as f:
        ecrivain = csv.DictWriter(f, fieldnames=COLONNES_MANIFESTE)
        ecrivain.writeheader()
        ecrivain.writerows(manifeste)

    print("\nImages propres par classe et par type :")
    for classe in CLASSES:
        types = {}
        for m in manifeste:
            if m["classe"] == classe:
                types[m["type"]] = types.get(m["type"], 0) + 1
        alerte = "  <-- MOINS DE 4 IMAGES, A SIGNALER" if sum(types.values()) < 4 else ""
        print(f"  {classe:>14} : {sum(types.values()):3d}  {types}{alerte}")


if __name__ == "__main__":
    main()
