# Reconnaissance de billets FCFA (BCEAO)

## Etat du projet

- Termine : donnees (nettoyage, dedoublonnage, decoupage, augmentation), entrainement sur Google Colab (GPU),
  evaluation. Le modele entraine est dans `modele/mobilenet_billets.pt` : `predire.py` fonctionne sur CPU.
- Resultats sur le test principal (19 images) : **89.5 % de bonnes reponses avec TTA** (84.2 % sans),
  contre 42.1 % pour un petit CNN entraine de zero. Details et limites : [RESULTATS.md](RESULTATS.md).
- Principales limites : billets issus du web (pas de photos de vrais billets), test tres petit, seuil trop
  permissif, un billet BEAC de 500 F reconnu a tort comme 500 F BCEAO.
- Les figures qui montrent des images du jeu de donnees (planche d'augmentation, planche des erreurs) ne sont
  pas publiees : images de sites tiers et photos personnelles. Elles sont decrites dans `RESULTATS.md`.

Une photo de telephone en entree, la valeur du billet en sortie (`Billet de 500 F`, `Billet de 1 000 F`,
`Billet de 2 000 F`, `Billet de 5 000 F`, `Billet de 10 000 F`), ou `Reprends la photo` si le modele
n'est pas assez sur ou ne voit pas de billet.

Tout tourne en local, sur CPU, sans connexion ni API externe. Modele : MobileNetV3-Large
pre-entraine sur ImageNet, adapte a 6 classes par transfert d'apprentissage.

- Resultats chiffres : [RESULTATS.md](RESULTATS.md)

Le code a été écrit avec l'assistance de Claude Code, comme autorisé lors de l'entretien. L'auteur peut expliquer chaque choix technique et chaque fichier.

## Installation

Python 3.10 ou plus recent.

```
git clone https://github.com/7yadjiman7/reconnaissance-billets-fcfa.git
cd reconnaissance-billets-fcfa
python -m venv .venv
.venv\Scripts\activate            (Windows)   ou   source .venv/bin/activate   (Linux, macOS)
pip install -r requirements.txt
```

`requirements.txt` installe la version CPU de PyTorch (plus legere).

## Prediction (demo)

```
python predire.py ma_photo.jpg --details
```

Exemple de sortie (billet de 500 F du test) :

```
Billet de 500 F
```

Autres options :

```
python predire.py photo.jpg
python predire.py photo.jpg --details      affiche aussi les probabilites des 6 classes
python predire.py photo.jpg --sans-tta     sans la moyenne sur 4 rotations (TTA active par defaut)
```

Le modele entraine est fourni dans `modele/mobilenet_billets.pt` (poids, liste des classes et seuil).

## Interface web (bonus)

```
python app.py
```

puis ouvrir http://127.0.0.1:7860 : photo par webcam ou par fichier. L'application appelle exactement
la meme fonction que `predire.py`.

## Reentrainer

Les images ne sont pas dans le depot (voir « Donnees »). Une fois `data/brut/` reconstitue :

```
python scripts/nettoyer.py          recadrages de data/sources.csv -> data/propre/
python scripts/dedoublonner.py      signale les doublons (hachage perceptuel)
python scripts/decouper.py          train / val / test sur les originaux (graine 42)
python scripts/augmenter.py         variantes sur disque -> data/augmente/
python scripts/inventaire.py        tableau classe x ensemble x type
python scripts/preparer_zip_colab.py --avec_code   archive data_colab.zip pour Colab (a ne pas publier)
python entrainer.py --modele mobilenet --epoques 8
python entrainer.py --modele cnn --epoques 12
python evaluer.py
```

## Entrainer sur Google Colab (recommande)

Sur un PC sans GPU et avec peu de memoire, l'entrainement local a ete arrete par le systeme. Procedure Colab :

1. Sur le PC, preparer l'archive (images nettoyees et augmentees, `decoupage.csv`, code) :
   ```
   python scripts/preparer_zip_colab.py --avec_code
   ```
   Elle produit `data_colab.zip` a la racine du projet. Ne pas la publier (images de sites tiers, photos personnelles).
2. Ouvrir `notebooks/entrainement_colab.ipynb` dans Google Colab (*Fichier > Importer un notebook*),
   puis *Execution > Modifier le type d'execution > GPU*.
3. Executer les cellules dans l'ordre ; a l'etape 2, envoyer `data_colab.zip` (ou le deposer dans Google Drive).
   Le notebook entraine MobileNet puis le petit CNN, affiche la courbe du seuil, evalue, teste `predire.py`
   et compare les deux modeles.
4. A la fin, `resultats_colab.zip` est telecharge automatiquement (dossiers `modele/` et `resultats/`).
   Le dezipper **a la racine du projet** sur le PC :
   ```
   tar -xf resultats_colab.zip          (Windows 10+, ou clic droit > Extraire tout, ou unzip sous Linux/macOS)
   ```
5. Verifier en local, sans GPU : `python predire.py <photo> --details`. Le modele est sauvegarde sur CPU et
   recharge avec `map_location="cpu"`.

## Donnees (a lire)

L'enonce demandait 30 photos personnelles par billet. Je ne possede pas les 5 billets et ne pouvais
pas me les procurer avant la soutenance. Ecart assume :

- **Billets** : 5 a 8 images par coupure trouvees sur le web (Google Images), soit 38 images propres
  apres nettoyage (6 pour 500 F, 8 pour chacune des autres coupures). Une image a ete exclue (filigrane
  impossible a retirer). Le detail image par image (type scan ou photo reelle, face, filigrane,
  recadrage, remarque) est dans [data/sources.csv](data/sources.csv).
- **Classe `pas_de_billet`** : deux sortes d'images.
  - Photos sans billet (table, lit, sol, mains, cahier, tickets, tissus...), dans `data/brut/pas_de_billet/` :
    57 images web apres nettoyage, plus 19 photos de telephone prises par le candidat (transmises par
    WhatsApp, qui efface l'EXIF : leur origine est declaree dans `data/sources.csv`). Elles servent
    aussi de fonds pour coller les billets scannes.
  - Billets d'autres monnaies et pieces (type `autre_billet`, 27 images : euros, dollars, rands, BEAC d'Afrique centrale),
    exemples negatifs qui ne servent **jamais** de fonds. Deux billets BCEAO de l'ancienne serie ont ete
    exclus (trop proches des billets actuels).
  Toutes les decisions (reclassement, recadrage de filigrane, exclusion, doublon) sont dans `data/sources.csv`.
- Tout le reste du volume vient de l'augmentation (collage sur fond, perspective, eclairage, usure
  simulee, flou, compression...).

Les images de billets proviennent de sites tiers : elles ne sont pas publiees ici (`data/` est dans
`.gitignore`, sauf `data/sources.csv`). Pour reconstruire le jeu : rechercher sur Google Images des
billets BCEAO de la serie actuelle (« billet 1000 francs CFA BCEAO » etc.), les deposer dans
`data/brut/<classe>/` avec `<classe>` parmi `500, 1000, 2000, 5000, 10000`, puis adapter les lignes de
`data/sources.csv` (fichier source et boite de recadrage).

## Structure

```
predire.py, app.py, entrainer.py, evaluer.py   scripts principaux
src/pretraitement.py   chargement (EXIF), redimensionnement, normalisation : partage partout
src/donnees.py         lecture de decoupage.csv, Dataset PyTorch
src/modeles.py         MobileNetV3 adapte + petit CNN
src/augmentation.py    fonctions d'augmentation hors ligne
src/decision.py        regle "Reprends la photo" et choix du seuil
scripts/               nettoyage, dedoublonnage, decoupage, augmentation, inventaire
modele/                modeles entraines (MobileNetV3 et petit CNN : poids, classes, seuil)
resultats/             courbes d'entrainement, courbe du seuil, matrices de confusion
RESULTATS.md           resultats chiffres, erreurs expliquees, limites
```
