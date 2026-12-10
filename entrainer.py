"""Entrainement d'un modele: python entrainer.py --modele mobilenet|cnn --epoques N

mobilenet: phase 1 (tete seule, lr 1e-3) puis phase 2 (derniers blocs degeles, lr 1e-4),
           arret anticipe sur la perte de validation.
cnn      : petit CNN entraine de zero (lr 1e-3), meme arret anticipe.
A la fin: choix du seuil sur la validation, sauvegarde du meilleur modele et des courbes.
"""

import argparse
import copy
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # pas de fenetre: on enregistre les figures dans des fichiers
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.decision import choisir_seuil  # noqa: E402
from src.donnees import DatasetBillets, lire_decoupage, poids_des_classes, selectionner  # noqa: E402
from src.modeles import (CLASSES, creer_modele, degeler_derniers_blocs, geler_backbone,  # noqa: E402
                         passer_en_entrainement, sauver_modele)
from src.pretraitement import transformation_entrainement, transformation_evaluation  # noqa: E402

RACINE = Path(__file__).resolve().parent
# GPU si disponible (Google Colab), sinon CPU
APPAREIL = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fixer_graines(graine):
    """Fixe les graines de random, numpy et torch pour des resultats reproductibles."""
    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)


def entrainer_une_epoque(modele, chargeur, critere, optimiseur):
    """Une passe sur les donnees d'entrainement. Renvoie (perte moyenne, precision)."""
    passer_en_entrainement(modele)
    perte_totale, justes, total = 0.0, 0, 0
    for images, etiquettes in chargeur:
        images, etiquettes = images.to(APPAREIL), etiquettes.to(APPAREIL)
        optimiseur.zero_grad()             # remet les gradients a zero
        sorties = modele(images)           # propagation avant
        perte = critere(sorties, etiquettes)
        perte.backward()                   # retropropagation: calcule les gradients
        optimiseur.step()                  # met a jour les poids
        perte_totale += perte.item() * len(etiquettes)
        justes += (sorties.argmax(dim=1) == etiquettes).sum().item()
        total += len(etiquettes)
    return perte_totale / total, justes / total


def evaluer_une_epoque(modele, chargeur, critere):
    """Mesure sur la validation. Renvoie (perte, precision, probabilites, vraies classes)."""
    # model.eval(): Dropout desactive et BatchNorm utilise ses statistiques apprises
    modele.eval()
    perte_totale, toutes_probas, toutes_vraies = 0.0, [], []
    with torch.no_grad():
        for images, etiquettes in chargeur:
            images, etiquettes = images.to(APPAREIL), etiquettes.to(APPAREIL)
            sorties = modele(images)
            perte_totale += critere(sorties, etiquettes).item() * len(etiquettes)
            toutes_probas.append(torch.softmax(sorties, dim=1).cpu().numpy())
            toutes_vraies.append(etiquettes.cpu().numpy())
    probas, vraies = np.concatenate(toutes_probas), np.concatenate(toutes_vraies)
    return perte_totale / len(vraies), float((probas.argmax(1) == vraies).mean()), probas, vraies


def entrainer_phase(modele, chargeurs, critere, lr, epoques, patience, historique, nom_phase):
    """Entraine avec Adam et arret anticipe. Renvoie le meilleur etat (selon la perte de val)."""
    parametres = [p for p in modele.parameters() if p.requires_grad]
    optimiseur = torch.optim.Adam(parametres, lr=lr)
    meilleure_perte, meilleur_etat, sans_progres = float("inf"), None, 0
    for epoque in range(1, epoques + 1):
        debut = time.time()
        perte_tr, prec_tr = entrainer_une_epoque(modele, chargeurs["train"], critere, optimiseur)
        perte_val, prec_val, _, _ = evaluer_une_epoque(modele, chargeurs["val"], critere)
        historique.append({"phase": nom_phase, "perte_train": perte_tr, "precision_train": prec_tr,
                           "perte_val": perte_val, "precision_val": prec_val})
        print(f"[{nom_phase}] epoque {epoque}/{epoques}  perte {perte_tr:.3f}/{perte_val:.3f}  "
              f"precision {prec_tr:.3f}/{prec_val:.3f}  ({time.time() - debut:.0f} s)", flush=True)
        if perte_val < meilleure_perte:
            meilleure_perte, sans_progres = perte_val, 0
            meilleur_etat = copy.deepcopy(modele.state_dict())
        else:
            sans_progres += 1
            if sans_progres >= patience:
                print(f"[{nom_phase}] arret anticipe: pas d'amelioration depuis {patience} epoques")
                break
    return meilleur_etat, meilleure_perte


def tracer_courbes(historique, chemin):
    """Courbes de perte et de precision (train et validation) par epoque."""
    x = range(1, len(historique) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for cle, axe, titre in [("perte", axes[0], "Perte"), ("precision", axes[1], "Precision")]:
        axe.plot(x, [h[f"{cle}_train"] for h in historique], label="train")
        axe.plot(x, [h[f"{cle}_val"] for h in historique], label="validation")
        axe.set_title(titre)
        axe.set_xlabel("epoque")
        axe.legend()
    figure.tight_layout()
    figure.savefig(chemin, dpi=110)
    plt.close(figure)


def tracer_seuil(seuils, courbe, seuil, chemin):
    """Precision sur les reponses donnees et taux de rejet en fonction du seuil."""
    figure, axe = plt.subplots(figsize=(7, 4))
    axe.plot(seuils, [c[0] for c in courbe], label="precision sur les reponses donnees")
    axe.plot(seuils, [c[1] for c in courbe], label="taux de 'Reprends la photo' (billets)")
    axe.axhline(0.95, color="grey", linestyle=":", label="objectif 95 %")
    axe.axvline(seuil, color="red", linestyle="--", label=f"seuil choisi = {seuil:.2f}")
    axe.set_xlabel("seuil s")
    axe.set_ylim(-0.02, 1.02)
    axe.legend(loc="lower left", fontsize=8)
    figure.tight_layout()
    figure.savefig(chemin, dpi=110)
    plt.close(figure)


def creer_chargeurs(lignes, batch, workers, limite, graine):
    """DataLoaders train (melange + augmentation a la volee) et val (transformation fixe)."""
    train, val = selectionner(lignes, "train"), selectionner(lignes, "val")
    if limite:  # mode test rapide: sous-echantillon
        generateur = random.Random(graine)
        train, val = generateur.sample(train, min(limite, len(train))), val[:limite]
    jeux = {"train": DatasetBillets(train, transformation_entrainement()),
            "val": DatasetBillets(val, transformation_evaluation())}
    chargeurs = {nom: DataLoader(jeu, batch_size=batch, shuffle=(nom == "train"),
                                 num_workers=workers, persistent_workers=workers > 0)
                 for nom, jeu in jeux.items()}
    return chargeurs, train


def main():
    """Lit les arguments, entraine, choisit le seuil et sauvegarde."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modele", choices=["mobilenet", "cnn"], default="mobilenet")
    parser.add_argument("--epoques", type=int, default=8, help="epoques max (phase 2 pour mobilenet)")
    parser.add_argument("--epoques_tete", type=int, default=6, help="epoques de la phase 1 (mobilenet)")
    parser.add_argument("--blocs_degeles", type=int, default=4)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limite", type=int, default=0, help="nombre max d'images (test rapide)")
    parser.add_argument("--decoupage", default="data/decoupage.csv")
    parser.add_argument("--graine", type=int, default=42)
    args = parser.parse_args()

    fixer_graines(args.graine)
    lignes = lire_decoupage(RACINE / args.decoupage)
    chargeurs, lignes_train = creer_chargeurs(lignes, args.batch, args.workers, args.limite, args.graine)
    # label_smoothing=0.1: la cible n'est plus 100 % pour la bonne classe mais 90 % + 10 % repartis
    critere = nn.CrossEntropyLoss(weight=poids_des_classes(lignes_train).to(APPAREIL), label_smoothing=0.1)
    modele = creer_modele(args.modele).to(APPAREIL)
    print(f"Appareil de calcul: {APPAREIL}")
    historique = []

    if args.modele == "mobilenet":
        geler_backbone(modele)
        etat, _ = entrainer_phase(modele, chargeurs, critere, 1e-3, args.epoques_tete,
                                  args.patience, historique, "phase 1")
        modele.load_state_dict(etat)
        degeler_derniers_blocs(modele, args.blocs_degeles)
        etat_2, _ = entrainer_phase(modele, chargeurs, critere, 1e-4, args.epoques,
                                    args.patience, historique, "phase 2")
        etat = etat_2 or etat
    else:
        etat, _ = entrainer_phase(modele, chargeurs, critere, 1e-3, args.epoques,
                                  args.patience, historique, "cnn")
    modele.load_state_dict(etat)

    # Seuil choisi sur la validation avec le meilleur modele
    _, _, probas, vraies = evaluer_une_epoque(modele, chargeurs["val"], critere)
    seuil, seuils, courbe = choisir_seuil(probas, vraies, CLASSES)
    print(f"Seuil choisi sur la validation: {seuil:.2f}")

    dossier_resultats = RACINE / "resultats"
    dossier_resultats.mkdir(exist_ok=True)
    (RACINE / "modele").mkdir(exist_ok=True)
    suffixe = "" if args.modele == "mobilenet" else "_cnn"
    tracer_seuil(seuils, courbe, seuil, dossier_resultats / f"seuil{suffixe}.png")
    tracer_courbes(historique, dossier_resultats / f"courbes_{args.modele}.png")
    with open(dossier_resultats / f"historique_{args.modele}.json", "w", encoding="utf-8") as f:
        json.dump({"historique": historique, "seuil": seuil, "arguments": vars(args)}, f, indent=2)
    nom_fichier = "mobilenet_billets.pt" if args.modele == "mobilenet" else "cnn_billets.pt"
    sauver_modele(RACINE / "modele" / nom_fichier, modele, args.modele, seuil)
    print(f"Modele sauvegarde: modele/{nom_fichier}")


if __name__ == "__main__":
    main()
