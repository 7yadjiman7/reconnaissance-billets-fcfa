"""Inventaire du jeu de donnees.

Sans data/decoupage.csv: compte les images brutes et propres par classe.
Avec: affiche le tableau classe x ensemble x type (originaux et variantes)
et l'ecrit dans resultats/inventaire.md (a recopier dans RESULTATS.md).
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.append(str(RACINE))

from src.donnees import CLASSES, lire_decoupage  # noqa: E402

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def compter_dossiers(dossier):
    """Nombre d'images dans chaque sous-dossier (classe) d'un dossier."""
    if not dossier.exists():
        return {}
    return {d.name: sum(1 for f in d.iterdir() if f.suffix.lower() in EXTENSIONS)
            for d in sorted(dossier.iterdir()) if d.is_dir()}


def tableau_decoupage(lignes):
    """Tableau Markdown: pour chaque classe et ensemble, originaux par type et variantes."""
    originaux = Counter((l["classe"], l["ensemble"], l["type"]) for l in lignes if l["augmentee"] == "non")
    variantes = Counter((l["classe"], l["ensemble"]) for l in lignes if l["augmentee"] == "oui")
    types = sorted({l["type"] for l in lignes})
    entete = "| Classe | Ensemble | " + " | ".join(f"originaux {t}" for t in types) + " | variantes | total |"
    texte = [entete, "|" + "---|" * (len(types) + 4)]
    for classe in CLASSES:
        for ensemble in ["train", "val", "test"]:
            nombres = [originaux[(classe, ensemble, t)] for t in types]
            total = sum(nombres) + variantes[(classe, ensemble)]
            texte.append(f"| {classe} | {ensemble} | " + " | ".join(str(n) for n in nombres)
                         + f" | {variantes[(classe, ensemble)]} | {total} |")
    return "\n".join(texte)


def main():
    """Affiche l'inventaire adapte a l'etape ou en est le projet."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoupage", default="data/decoupage.csv")
    args = parser.parse_args()

    for nom in ["brut", "propre"]:
        print(f"Images dans data/{nom}: {compter_dossiers(RACINE / 'data' / nom)}")
    chemin = RACINE / args.decoupage
    if chemin.exists():
        tableau = tableau_decoupage(lire_decoupage(chemin))
        print("\n" + tableau)
        (RACINE / "resultats").mkdir(exist_ok=True)
        (RACINE / "resultats" / "inventaire.md").write_text(tableau + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
