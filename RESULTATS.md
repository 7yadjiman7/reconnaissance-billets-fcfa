# Resultats

Modele final : **MobileNetV3-Large** en transfert d'apprentissage (`modele/mobilenet_billets.pt`), compare a un
petit CNN entraine de zero (`modele/cnn_billets.pt`). Entrainement sur Google Colab (GPU, torch 2.14.1),
evaluation par `evaluer.py`. Les chiffres ci-dessous sont recopies des fichiers ecrits par ces scripts
(`resultats/evaluation.md`, `resultats/historique_*.json`, gardes en local).

**A lire d'abord** : le test principal ne contient que 19 images (10 billets, 9 sans billet). Une erreur
fait varier un pourcentage d'environ 5 points. Les billets sont des images trouvees sur le web, pas des
photos de vrais billets prises pour ce projet (voir README, section Donnees).

## 1. Donnees (sortie de `scripts/inventaire.py`)

| Classe | Ensemble | originaux autre_billet | originaux photo_reelle | originaux photo_telephone | originaux photo_web | originaux scan | variantes | total |
|---|---|---|---|---|---|---|---|---|
| 500 | train | 0 | 0 | 0 | 0 | 3 | 651 | 654 |
| 500 | val | 0 | 0 | 0 | 0 | 1 | 80 | 81 |
| 500 | test | 0 | 2 | 0 | 0 | 0 | 0 | 2 |
| 1000 | train | 0 | 0 | 0 | 0 | 5 | 650 | 655 |
| 1000 | val | 0 | 0 | 0 | 0 | 1 | 80 | 81 |
| 1000 | test | 0 | 2 | 0 | 0 | 0 | 0 | 2 |
| 2000 | train | 0 | 2 | 0 | 0 | 3 | 650 | 655 |
| 2000 | val | 0 | 0 | 0 | 0 | 1 | 80 | 81 |
| 2000 | test | 0 | 2 | 0 | 0 | 0 | 0 | 2 |
| 5000 | train | 0 | 1 | 0 | 0 | 4 | 650 | 655 |
| 5000 | val | 0 | 0 | 0 | 0 | 1 | 80 | 81 |
| 5000 | test | 0 | 2 | 0 | 0 | 0 | 0 | 2 |
| 10000 | train | 0 | 2 | 0 | 0 | 3 | 650 | 655 |
| 10000 | val | 0 | 1 | 0 | 0 | 0 | 80 | 81 |
| 10000 | test | 0 | 2 | 0 | 0 | 0 | 0 | 2 |
| pas_de_billet | train | 22 | 0 | 15 | 51 | 0 | 704 | 792 |
| pas_de_billet | val | 2 | 0 | 1 | 3 | 0 | 84 | 90 |
| pas_de_billet | test | 3 | 0 | 3 | 3 | 0 | 0 | 9 |

141 images originales (38 billets, 103 sans billet) et 4 439 variantes. Le decoupage est fait sur les
originaux avant l'augmentation : aucune variante d'une image du test n'est vue a l'entrainement.
`autre_billet` = billets etrangers et pieces, utilises comme exemples negatifs (dont un 500 F BEAC du
Congo force dans le test).

## 2. Entrainement

| Modele | Deroulement | Meilleure perte val | Precision val (meme epoque) |
|---|---|---|---|
| MobileNetV3 | phase 1 : 6 epoques (tete seule, lr 1e-3) ; phase 2 : 8 epoques (4 derniers blocs, lr 1e-4) | 0.630 (epoque 14) | 92.1 % |
| Petit CNN | 4 epoques (lr 1e-3), arret anticipe apres 3 epoques sans progres | 1.677 (epoque 1) | 40.8 % |

- MobileNet : la precision de validation passe de 67 % (fin de phase 1) a 92 % (phase 2) : degeler les
  derniers blocs est ce qui fait la difference. La perte de validation baissait encore a la derniere
  epoque : un entrainement plus long aurait probablement aide.
- Petit CNN : il n'apprend presque rien avec si peu d'images originales.
- Courbes : `resultats/courbes_mobilenet.png`, `resultats/courbes_cnn.png`.

## 3. Seuil de confiance

Regle : plus petit seuil `s` (de 0.30 a 0.99) donnant au moins 95 % de precision sur les reponses donnees,
mesure sur la validation (`resultats/seuil.png`).

- **MobileNet : s = 0.30**, la plus petite valeur testee. Sur la validation, la precision depasse deja
  95 % (environ 96 %) sans rien rejeter de plus, et environ 6 % des billets recoivent « Reprends la photo ».
- Petit CNN : s = 0.89.

Limite : la validation ne contient qu'un original par billet (plus ses variantes), elle est trop facile.
Le seuil est donc approximatif et trop permissif sur de nouvelles images (voir la section 4).

## 4. Resultats sur le test

Deux mesures : **principal** = les 19 images originales du test ; **augmente** = 20 variantes de chacune
(380 images, graine 2026, fonds pris dans le test uniquement).

| Modele | Mesure | Images | Bonnes reponses sans seuil | Precision sur reponses donnees | Taux 'Reprends' (billets BCEAO) | 'Reprends' sur photos sans billet | 'Reprends' sur billets etrangers |
|---|---|---|---|---|---|---|---|
| mobilenet | principal | 19 | 84.2% | 75.0% | 0.0% | 83.3% | 66.7% (3 img) |
| mobilenet + TTA | principal | 19 | 89.5% | 81.8% | 0.0% | 100.0% | 66.7% (3 img) |
| mobilenet | augmente | 380 | 78.7% | 71.7% | 12.5% | 95.8% | 70.0% (60 img) |
| mobilenet + TTA | augmente | 380 | 80.0% | 74.3% | 14.0% | 97.5% | 73.3% (60 img) |
| cnn | principal | 19 | 42.1% | - | 100.0% | 100.0% | 100.0% (3 img) |
| cnn | augmente | 380 | 28.9% | 100.0% | 99.0% | 100.0% | 100.0% (60 img) |

Lecture :
- **Transfert d'apprentissage contre CNN** : 84.2 % contre 42.1 % sur le test principal. Le petit CNN,
  avec son seuil de 0.89, dit presque toujours « Reprends la photo » (« - » = il ne repond jamais).
- **TTA** (moyenne sur l'image tournee de 0, 90, 180 et 270 degres) : meilleure sur les deux mesures
  (+5.3 points sur le principal, +1.3 sur l'augmente). Elle est donc **activee par defaut** dans
  `predire.py` et `app.py` (`--sans-tta` pour la desactiver).
- **Ecart avec l'objectif** : la precision sur les reponses donnees vaut 75 a 82 % sur le test, loin des
  95 % obtenus sur la validation. Le seuil choisi sur une validation trop facile ne filtre presque rien.
- Les billets BCEAO du test principal ne sont jamais rejetes (0 %) ; sur le test augmente (flou,
  ombres, billet partiellement hors champ), 12.5 a 14 % le sont, ce qui est le comportement voulu.

Le rapport detaille par classe (precision, rappel, F1) est ecrit par `evaluer.py` dans `resultats/evaluation.md` (garde en local).

### Matrices de confusion

| | Test principal | Test augmente |
|---|---|---|
| MobileNet | ![](resultats/confusion_mobilenet_principal.png) | ![](resultats/confusion_mobilenet_augmente.png) |
| Petit CNN | ![](resultats/confusion_cnn_principal.png) | ![](resultats/confusion_cnn_augmente.png) |

Confusions les plus frequentes de MobileNet sur le test augmente : 500 -> pas_de_billet (17 images),
1000 -> 10000 (13), pas_de_billet -> 500 (10).

## 5. Trois erreurs expliquees (MobileNet, test principal)

1. **`1000_07` (photo de plusieurs billets de 1 000 F uses, en eventail) -> 10 000 F**, confiance 0.49
   (0.52 avec TTA).
   Cause probable : les deux billets partagent la meme mise en page ; ici plusieurs billets uses se
   chevauchent et le chiffre n'est pas lisible en entier. Le 1 000 n'a d'ailleurs aucune photo reelle a
   l'entrainement (5 scans seulement).
   Piste : photographier de vrais billets de 1 000 F uses ; ajouter des variantes avec plusieurs billets
   qui se chevauchent.

2. **`pdb_images_27` (photo web sans billet) -> 5 000 F**, confiance 0.31.
   Cause probable : confiance a peine au-dessus du seuil 0.30 ; le seuil est trop bas. Avec la TTA,
   cette image est bien rejetee.
   Piste : regler le seuil sur une validation faite de vraies photos ; ajouter des photos sans billet
   proches de la scene (tissus, papiers colores).

3. **`autre_images_14` (500 F BEAC du Congo) -> 500 F**, confiance 0.79 (0.77 avec TTA).
   Cause probable : le billet BEAC ressemble a un billet BCEAO (meme valeur faciale, meme ecriture) et
   seulement deux images de billets BEAC (serie actuelle, dont une ou le billet n'est que partiellement
   visible) etaient a l'entrainement, aucune de cette ancienne serie. Un seuil ne suffit pas : le modele est
   confiant.
   Piste : beaucoup plus de billets BEAC et etrangers dans `pas_de_billet`, ou une classe separee
   « autre monnaie ».

## 6. Figures non publiees

Ces figures montrent des images du jeu de donnees (images de billets de sites tiers, photos personnelles
du candidat). Elles sont gardees en local et peuvent etre montrees en soutenance, mais ne sont pas sur
GitHub (`.gitignore`).

- `resultats/exemples_augmentation.png` : 25 variantes d'entrainement par classe. Billets colles sur des
  fonds (photos sans billet du train), tournes, en perspective, parfois partiellement hors champ, avec
  usure, ombres, doigt, flou et compression JPEG. Verifiee a l'oeil : les variantes ressemblent a des
  photos de telephone plausibles.
- `resultats/erreurs.png` : les erreurs de MobileNet (image, vraie classe, prediction, confiance), dont
  les trois erreurs de la section 5.

## 7. Reproduire

```
python predire.py chemin/vers/photo.jpg --details
python evaluer.py          # necessite data/ reconstruit (voir README)
```
