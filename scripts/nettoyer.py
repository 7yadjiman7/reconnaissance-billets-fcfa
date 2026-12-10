"""Nettoyage: produit data/propre/<classe>/ a partir de data/brut/ et de data/sources.csv.

data/brut/ n'est jamais modifie. Chaque ligne de sources.csv indique l'image brute
d'origine, la boite de recadrage (x0 y0 x1 y1, vide = image entiere) et si l'image
est gardee. Les photos pas_de_billet sont copiees telles quelles (orientation corrigee).
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.append(str(RACINE))

from src.pretraitement import charger_image  # noqa: E402

CLASSES_BILLETS = ["500", "1000", "2000", "5000", "10000"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MIN_PAS_DE_BILLET = 20
TAILLE_MAX_FOND = 1024  # cote max des photos pas_de_billet, pour limiter le disque


def lire_sources(chemin_csv):
    """Lit data/sources.csv et renvoie la liste des lignes (dictionnaires)."""
    with open(chemin_csv, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def nettoyer_billets(lignes, dossier_brut, dossier_propre):
    """Recadre et copie les images de billets gardees. Renvoie le nombre par classe."""
    compte = {classe: 0 for classe in CLASSES_BILLETS}
    for ligne in lignes:
        if ligne["garder"] != "oui":
            print(f"  exclue : {ligne['fichier']} ({ligne['remarque']})")
            continue
        image = charger_image(dossier_brut / ligne["source_brute"])
        if ligne["boite"].strip():
            x0, y0, x1, y1 = [int(v) for v in ligne["boite"].split()]
            image = image.crop((x0, y0, x1, y1))
        dossier = dossier_propre / ligne["classe"]
        dossier.mkdir(parents=True, exist_ok=True)
        image.save(dossier / ligne["fichier"], quality=95)
        compte[ligne["classe"]] += 1
    return compte


def lister_images(dossier):
    """Liste triee des fichiers image d'un dossier (vide si le dossier n'existe pas)."""
    if not dossier.exists():
        return []
    return sorted(p for p in dossier.iterdir() if p.suffix.lower() in EXTENSIONS)


def nettoyer_pas_de_billet(dossier_brut, dossier_propre):
    """Copie les photos sans billet (reduites a 1024 px). Utilise les fonds provisoires si besoin."""
    photos = lister_images(dossier_brut / "pas_de_billet")
    provisoires = lister_images(dossier_brut / "pas_de_billet_provisoire")
    if len(photos) < MIN_PAS_DE_BILLET and provisoires:
        print(f"  ATTENTION : seulement {len(photos)} vraies photos pas_de_billet. "
              f"Ajout de {len(provisoires)} fonds PROVISOIRES synthetiques.")
        photos = photos + provisoires
    sortie = dossier_propre / "pas_de_billet"
    if sortie.exists():
        shutil.rmtree(sortie)
    sortie.mkdir(parents=True)
    for numero, chemin in enumerate(photos, start=1):
        image = charger_image(chemin)
        image.thumbnail((TAILLE_MAX_FOND, TAILLE_MAX_FOND))
        prefixe = "prov" if "provisoire" in chemin.parent.name else "pdb"
        image.save(sortie / f"{prefixe}_{numero:02d}.jpg", quality=95)
    return len(photos)


def main():
    """Point d'entree: nettoie toutes les classes et signale les classes trop faibles."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brut", default="data/brut")
    parser.add_argument("--propre", default="data/propre")
    parser.add_argument("--sources", default="data/sources.csv")
    args = parser.parse_args()

    dossier_brut = RACINE / args.brut
    dossier_propre = RACINE / args.propre
    for classe in CLASSES_BILLETS:  # on repart de zero pour ne pas garder d'anciens fichiers
        if (dossier_propre / classe).exists():
            shutil.rmtree(dossier_propre / classe)

    compte = nettoyer_billets(lire_sources(RACINE / args.sources), dossier_brut, dossier_propre)
    compte["pas_de_billet"] = nettoyer_pas_de_billet(dossier_brut, dossier_propre)

    print("\nImages propres par classe :")
    for classe, nombre in compte.items():
        alerte = "  <-- MOINS DE 4 IMAGES, A SIGNALER" if nombre < 4 else ""
        print(f"  {classe:>14} : {nombre}{alerte}")


if __name__ == "__main__":
    main()
