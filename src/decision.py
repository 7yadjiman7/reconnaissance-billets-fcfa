"""Regle de decision ("Billet de X F" ou "Reprends la photo") et choix du seuil."""

import numpy as np
import torch

REPRENDS = "Reprends la photo"
CLASSE_REJET = "pas_de_billet"


def formater_valeur(classe):
    """'10000' -> 'Billet de 10 000 F' (espace entre les milliers)."""
    return f"Billet de {int(classe):,} F".replace(",", " ")


def decider(probabilites, classes, seuil):
    """Applique la regle: pas_de_billet ou confiance < seuil -> Reprends la photo."""
    indice = int(np.argmax(probabilites))
    if classes[indice] == CLASSE_REJET:
        return REPRENDS
    if probabilites[indice] < seuil:
        return REPRENDS
    return formater_valeur(classes[indice])


@torch.no_grad()
def calculer_probabilites(modele, tenseurs):
    """Probabilites softmax (numpy, une ligne par image) pour un lot de tenseurs."""
    # torch.no_grad(): pas de calcul de gradient en prediction (plus rapide, moins de memoire)
    logits = modele(tenseurs)
    # softmax: transforme les scores en probabilites positives dont la somme vaut 1
    return torch.softmax(logits, dim=1).numpy()


def mesurer_avec_seuil(probabilites, vraies, classes, seuil):
    """Pour un seuil: precision sur les reponses donnees et taux de rejet des billets.

    Une "reponse donnee" = le modele annonce une valeur de billet.
    Elle est juste si la vraie classe est cette valeur.
    Taux de rejet = part des vraies images de billets pour lesquelles on dit "Reprends la photo".
    """
    rejet = classes.index(CLASSE_REJET)
    predites = probabilites.argmax(axis=1)
    confiance = probabilites.max(axis=1)
    repond = (predites != rejet) & (confiance >= seuil)
    precision = float((predites[repond] == vraies[repond]).mean()) if repond.any() else float("nan")
    billets = vraies != rejet
    taux_rejet = float((~repond[billets]).mean()) if billets.any() else float("nan")
    return precision, taux_rejet


def choisir_seuil(probabilites, vraies, classes, precision_visee=0.95):
    """Plus petit seuil de 0.30 a 0.99 qui donne au moins 95 % de precision sur les reponses."""
    seuils = np.round(np.arange(0.30, 0.995, 0.01), 2)
    courbe = [mesurer_avec_seuil(probabilites, vraies, classes, s) for s in seuils]
    choisi = None
    for s, (precision, _) in zip(seuils, courbe):
        if precision >= precision_visee:
            choisi = float(s)
            break
    if choisi is None:  # objectif jamais atteint: on prend le seuil le plus prudent
        choisi = float(seuils[-1])
    return choisi, seuils, courbe
