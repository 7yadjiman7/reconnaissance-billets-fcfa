"""Fonds PROVISOIRES synthetiques pour la classe pas_de_billet.

A utiliser uniquement tant que les vraies photos du candidat (table, lit, sol,
main vide, cahier...) ne sont pas dans data/brut/pas_de_billet/. Ces images
(bois, tissu, carrelage, papier, objets simples) sont bien moins realistes que de
vraies photos : le modele entraine avec elles doit etre reentraine ensuite.
Sortie : data/brut/pas_de_billet_provisoire/.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

RACINE = Path(__file__).resolve().parent.parent
LARGEUR, HAUTEUR = 640, 480


def bruit_lisse(rng, flou):
    """Bruit aleatoire flou entre 0 et 1, de taille HAUTEUR x LARGEUR."""
    bruit = Image.fromarray((rng.random((HAUTEUR, LARGEUR)) * 255).astype(np.uint8))
    bruit = bruit.filter(ImageFilter.GaussianBlur(flou))
    tableau = np.asarray(bruit, dtype=np.float32)
    return (tableau - tableau.min()) / (tableau.max() - tableau.min() + 1e-6)


def couleur_aleatoire(rng, mini=40, maxi=230):
    """Couleur RGB aleatoire."""
    return np.array(rng.integers(mini, maxi, size=3), dtype=np.float32)


def texture_bois(rng):
    """Planche de bois: veines sinusoidales perturbees par du bruit."""
    y = np.arange(HAUTEUR)[:, None]
    veines = np.sin(y / rng.uniform(4, 12) + bruit_lisse(rng, 20) * 8) * 0.5 + 0.5
    brun = np.array([rng.uniform(90, 170), rng.uniform(55, 110), rng.uniform(25, 60)])
    return brun * (0.75 + 0.35 * veines[..., None])


def texture_tissu(rng):
    """Tissu ou drap: couleur unie, grain fin et plis doux."""
    plis = bruit_lisse(rng, 40)
    grain = rng.random((HAUTEUR, LARGEUR))
    return couleur_aleatoire(rng) * (0.7 + 0.3 * plis[..., None] + 0.08 * grain[..., None])


def texture_carrelage(rng):
    """Sol carrele: dalles de teinte proche separees par des joints."""
    base = couleur_aleatoire(rng, 120, 230)
    image = np.ones((HAUTEUR, LARGEUR, 3), dtype=np.float32) * base
    image *= (0.9 + 0.1 * bruit_lisse(rng, 3))[..., None]
    pas = int(rng.integers(80, 200))
    image[::pas, :, :] *= 0.6
    image[:, ::pas, :] *= 0.6
    return image


def texture_papier(rng):
    """Feuille ou cahier: fond clair, eclairage en degrade, lignes eventuelles."""
    degrade = np.linspace(rng.uniform(0.75, 1.0), rng.uniform(0.75, 1.0), LARGEUR)[None, :]
    image = couleur_aleatoire(rng, 190, 250) * degrade[..., None] * np.ones((HAUTEUR, 1, 1))
    if rng.random() < 0.5:
        image[::int(rng.integers(20, 35)), :, :] *= np.array([0.7, 0.75, 1.0])
    return image


def ajouter_objets(image, rng):
    """Ajoute quelques formes simples (telephone, ticket, stylo) sur l'image."""
    dessin = ImageDraw.Draw(image)
    for _ in range(int(rng.integers(0, 4))):
        x, y = int(rng.integers(0, LARGEUR)), int(rng.integers(0, HAUTEUR))
        l, h = int(rng.integers(20, 250)), int(rng.integers(10, 250))
        couleur = tuple(int(c) for c in couleur_aleatoire(rng, 0, 255))
        dessin.rectangle([x, y, x + l, y + h], fill=couleur)
    return image


def generer_fond(rng):
    """Genere un fond provisoire en tirant un type de texture au hasard."""
    textures = [texture_bois, texture_tissu, texture_carrelage, texture_papier]
    tableau = textures[int(rng.integers(0, len(textures)))](rng)
    image = Image.fromarray(np.clip(tableau, 0, 255).astype(np.uint8))
    return ajouter_objets(image, rng).filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.2)))


def main():
    """Ecrit N fonds provisoires dans data/brut/pas_de_billet_provisoire/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--graine", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.graine)
    sortie = RACINE / "data" / "brut" / "pas_de_billet_provisoire"
    sortie.mkdir(parents=True, exist_ok=True)
    for numero in range(1, args.n + 1):
        generer_fond(rng).save(sortie / f"provisoire_{numero:02d}.jpg", quality=90)
    print(f"{args.n} fonds provisoires ecrits dans {sortie.relative_to(RACINE)}")


if __name__ == "__main__":
    main()
