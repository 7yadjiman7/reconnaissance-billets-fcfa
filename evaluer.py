"""Evaluation des modeles sur le test, avec deux mesures distinctes.

1. Test principal : les originaux du test, sans transformation (chiffre officiel, tres peu d'images).
2. Test augmente  : 20 variantes de chaque original du test, graine differente de l'entrainement
                    (robustesse aux conditions de prise de vue, ce ne sont pas de vraies photos).
Sorties dans resultats/: confusion_<modele>_<mesure>.png, erreurs.png, evaluation.md, evaluation.json.
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, classification_report  # noqa: E402

from src.augmentation import augmenter_billet, augmenter_fond, creer_degradations  # noqa: E402
from src.decision import calculer_probabilites, decider, mesurer_avec_seuil  # noqa: E402
from src.donnees import CLASSES, est_un_fond, lire_decoupage, selectionner  # noqa: E402
from src.modeles import charger_modele  # noqa: E402
from src.pretraitement import charger_image, image_vers_tenseur  # noqa: E402

RACINE = Path(__file__).resolve().parent
FICHIERS_MODELES = {"mobilenet": "modele/mobilenet_billets.pt", "cnn": "modele/cnn_billets.pt"}


def generer_test_augmente(originaux, n_variantes, graine):
    """Cree n variantes de chaque original du test (fonds = photos pas_de_billet du test)."""
    rng = np.random.default_rng(graine)
    degradations = creer_degradations(graine)
    fonds = [charger_image(RACINE / l["chemin"]) for l in originaux if est_un_fond(l)]
    dossier = RACINE / "data" / "augmente" / "test"
    shutil.rmtree(dossier, ignore_errors=True)
    lignes = []
    for ligne in originaux:
        image = charger_image(RACINE / ligne["chemin"])
        (dossier / ligne["classe"]).mkdir(parents=True, exist_ok=True)
        for numero in range(n_variantes):
            if est_un_fond(ligne):
                variante = augmenter_fond(image, rng, degradations)
            else:
                variante = augmenter_billet(image, ligne["collage"] == "oui", fonds, rng, degradations)
            chemin = dossier / ligne["classe"] / f"{Path(ligne['chemin']).stem}_test{numero:02d}.jpg"
            variante.save(chemin, quality=92)
            lignes.append({**ligne, "chemin": chemin.relative_to(RACINE).as_posix(), "augmentee": "oui"})
    return lignes


def probabilites_lignes(modele, lignes, tta=False, taille_lot=64):
    """Probabilites pour toutes les images listees (TTA: moyenne sur 4 rotations)."""
    angles = [0, 90, 180, 270] if tta else [0]
    resultats = []
    for debut in range(0, len(lignes), taille_lot):
        images = [charger_image(RACINE / l["chemin"]) for l in lignes[debut:debut + taille_lot]]
        somme = 0
        for angle in angles:
            lot = torch.cat([image_vers_tenseur(im.rotate(angle, expand=True)) for im in images])
            somme = somme + calculer_probabilites(modele, lot)
        resultats.append(somme / len(angles))
    return np.concatenate(resultats)


def taux_reprends(messages, indices):
    """Part des images listees pour lesquelles la reponse est 'Reprends la photo'."""
    if not indices:
        return float("nan")
    return float(np.mean([messages[i] == "Reprends la photo" for i in indices]))


def mesurer(lignes, probas, vraies, seuil):
    """Toutes les mesures d'un modele sur une mesure de test.

    Les photos sans billet (fonds) et les billets etrangers sont comptes a part:
    pour les deux, la bonne reponse est 'Reprends la photo'.
    """
    precision, rejet = mesurer_avec_seuil(probas, vraies, CLASSES, seuil)
    messages = [decider(p, CLASSES, seuil) for p in probas]
    fonds = [i for i, l in enumerate(lignes) if est_un_fond(l)]
    etrangers = [i for i, l in enumerate(lignes) if l["type"] == "autre_billet"]
    return {
        "nb_images": int(len(vraies)),
        "bonnes_reponses_sans_seuil": float((probas.argmax(1) == vraies).mean()),
        "precision_reponses_donnees": precision,
        "taux_reprends_billets": rejet,
        "reprends_sans_billet": taux_reprends(messages, fonds),
        "reprends_billets_etrangers": taux_reprends(messages, etrangers),
        "nb_billets_etrangers": len(etrangers),
    }


def sauver_confusion(probas, vraies, titre, chemin):
    """Matrice de confusion (lignes = vraies classes, colonnes = classes predites)."""
    figure, axe = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay.from_predictions(vraies, probas.argmax(1), labels=range(len(CLASSES)),
                                            display_labels=CLASSES, ax=axe, colorbar=False,
                                            xticks_rotation=45)
    axe.set_title(titre)
    figure.tight_layout()
    figure.savefig(chemin, dpi=110)
    plt.close(figure)


def lister_erreurs(lignes, probas, vraies, mesure):
    """Images dont la classe la plus probable n'est pas la vraie classe."""
    erreurs = []
    for ligne, p, v in zip(lignes, probas, vraies):
        if p.argmax() != v:
            erreurs.append({"chemin": ligne["chemin"], "vraie": CLASSES[v], "predite": CLASSES[p.argmax()],
                            "confiance": float(p.max()), "mesure": mesure})
    return erreurs


def sauver_planche_erreurs(erreurs, chemin, maximum=15):
    """Planche des erreurs: image, vraie classe, prediction, confiance."""
    erreurs = erreurs[:maximum]
    if not erreurs:
        return
    colonnes = 5
    rangees = (len(erreurs) + colonnes - 1) // colonnes
    figure, axes = plt.subplots(rangees, colonnes, figsize=(3 * colonnes, 3.3 * rangees))
    for axe in np.atleast_1d(axes).ravel():
        axe.axis("off")
    for axe, erreur in zip(np.atleast_1d(axes).ravel(), erreurs):
        axe.imshow(charger_image(RACINE / erreur["chemin"]))
        axe.set_title(f"vraie {erreur['vraie']} / predite {erreur['predite']}\n"
                      f"confiance {erreur['confiance']:.2f} ({erreur['mesure']})", fontsize=8)
    figure.tight_layout()
    figure.savefig(chemin, dpi=100)
    plt.close(figure)


def pourcent(valeur):
    """0.953 -> '95.3%' ; valeur absente (nan, ex. aucune reponse donnee) -> '-'."""
    return "-" if np.isnan(valeur) else f"{valeur:.1%}"


def ligne_tableau(nom, mesure, m):
    """Une ligne du tableau Markdown de synthese."""
    return (f"| {nom} | {mesure} | {m['nb_images']} | {pourcent(m['bonnes_reponses_sans_seuil'])} | "
            f"{pourcent(m['precision_reponses_donnees'])} | {pourcent(m['taux_reprends_billets'])} | "
            f"{pourcent(m['reprends_sans_billet'])} | {pourcent(m['reprends_billets_etrangers'])} "
            f"({m['nb_billets_etrangers']} img) |")


def main():
    """Evalue chaque modele disponible sur les deux mesures et ecrit les resultats."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modeles", nargs="+", default=["mobilenet", "cnn"])
    parser.add_argument("--n_variantes", type=int, default=20)
    parser.add_argument("--graine", type=int, default=2026, help="differente de celle de l'entrainement")
    args = parser.parse_args()

    dossier = RACINE / "resultats"
    dossier.mkdir(exist_ok=True)
    originaux = selectionner(lire_decoupage(RACINE / "data" / "decoupage.csv"), "test", "non")
    mesures = {"principal": originaux,
               "augmente": generer_test_augmente(originaux, args.n_variantes, args.graine)}

    resume, rapports, toutes_erreurs = {}, [], []
    tableau = ["| Modele | Mesure | Images | Bonnes reponses sans seuil | Precision sur reponses donnees "
               "| Taux 'Reprends' (billets BCEAO) | 'Reprends' sur photos sans billet "
               "| 'Reprends' sur billets etrangers |", "|---|---|---|---|---|---|---|---|"]
    for nom in args.modeles:
        if not (RACINE / FICHIERS_MODELES[nom]).exists():
            print(f"Modele {nom} absent, ignore.")
            continue
        modele, _, seuil = charger_modele(RACINE / FICHIERS_MODELES[nom])
        variantes_tta = [False, True] if nom == "mobilenet" else [False]
        for nom_mesure, lignes in mesures.items():
            vraies = np.array([CLASSES.index(l["classe"]) for l in lignes])
            for tta in variantes_tta:
                probas = probabilites_lignes(modele, lignes, tta)
                etiquette = nom + (" + TTA" if tta else "")
                m = mesurer(lignes, probas, vraies, seuil)
                resume[f"{etiquette} / {nom_mesure}"] = {**m, "seuil": seuil}
                tableau.append(ligne_tableau(etiquette, nom_mesure, m))
                if tta:
                    continue
                sauver_confusion(probas, vraies, f"{nom} - test {nom_mesure}",
                                 dossier / f"confusion_{nom}_{nom_mesure}.png")
                rapports.append(f"### {nom} - test {nom_mesure}\n\n```\n" + classification_report(
                    vraies, probas.argmax(1), labels=range(len(CLASSES)), target_names=CLASSES,
                    zero_division=0) + "```\n")
                if nom == "mobilenet":
                    toutes_erreurs += lister_erreurs(lignes, probas, vraies, nom_mesure)

    sauver_planche_erreurs(toutes_erreurs, dossier / "erreurs.png")
    with open(dossier / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump({"resume": resume, "erreurs_mobilenet": toutes_erreurs}, f, indent=2)
    texte = "\n".join(tableau) + "\n\n" + "\n".join(rapports)
    (dossier / "evaluation.md").write_text(texte, encoding="utf-8")
    print(texte)
    print(f"{len(toutes_erreurs)} erreurs MobileNet (sans seuil), planche: resultats/erreurs.png")


if __name__ == "__main__":
    main()
