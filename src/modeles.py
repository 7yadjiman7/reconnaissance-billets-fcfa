"""Les deux modeles: MobileNetV3-Large adapte (transfert d'apprentissage) et petit CNN maison."""

import torch
import torchvision
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

CLASSES = ["500", "1000", "2000", "5000", "10000", "pas_de_billet"]


def creer_mobilenet(nb_classes=6, pre_entraine=True):
    """MobileNetV3-Large (poids ImageNet si demande) dont la derniere couche a nb_classes sorties."""
    poids = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pre_entraine else None
    modele = mobilenet_v3_large(weights=poids)
    # Le classifieur d'origine se termine par Linear(1280, 1000) pour les 1000 classes
    # d'ImageNet: on le remplace par Linear(1280, 6) pour nos 6 classes.
    modele.classifier[3] = nn.Linear(modele.classifier[3].in_features, nb_classes)
    return modele


def geler_backbone(modele):
    """Phase 1: seuls les poids du classifieur seront entraines."""
    for parametre in modele.features.parameters():
        # requires_grad = False: PyTorch ne calcule plus de gradient pour ces poids,
        # donc l'optimiseur ne les modifie pas. Ils gardent ce qu'ils ont appris sur ImageNet.
        parametre.requires_grad = False


def degeler_derniers_blocs(modele, nb_blocs=4):
    """Phase 2: degele les nb_blocs derniers blocs de features (les plus specialises)."""
    for bloc in modele.features[-nb_blocs:]:
        for parametre in bloc.parameters():
            parametre.requires_grad = True


def passer_en_entrainement(modele):
    """model.train(), mais les BatchNorm des blocs geles restent en mode evaluation.

    Sinon leurs moyennes et variances internes seraient modifiees par nos images
    alors meme que leurs poids sont geles.
    """
    modele.train()
    for module in modele.modules():
        if isinstance(module, nn.BatchNorm2d):
            if not any(p.requires_grad for p in module.parameters()):
                module.eval()


def bloc_convolution(entree, sortie):
    """Bloc Conv 3x3 -> BatchNorm -> ReLU -> MaxPool (divise la taille par 2)."""
    return nn.Sequential(
        nn.Conv2d(entree, sortie, kernel_size=3, padding=1),
        nn.BatchNorm2d(sortie),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class PetitCNN(nn.Module):
    """Petit reseau convolutif entraine de zero (modele de comparaison)."""

    def __init__(self, nb_classes=6):
        """4 blocs de convolution (32, 64, 128, 256 filtres), pooling global, couche dense."""
        super().__init__()
        self.features = nn.Sequential(
            bloc_convolution(3, 32),
            bloc_convolution(32, 64),
            bloc_convolution(64, 128),
            bloc_convolution(128, 256),
        )
        self.pooling = nn.AdaptiveAvgPool2d(1)  # moyenne de chaque carte -> vecteur de 256
        self.classifieur = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, nb_classes))

    def forward(self, x):
        """Calcule les scores (logits) des classes pour un lot d'images."""
        x = self.pooling(self.features(x))
        return self.classifieur(torch.flatten(x, 1))


def creer_modele(nom, pre_entraine=True):
    """Cree le modele 'mobilenet' ou 'cnn'."""
    if nom == "mobilenet":
        return creer_mobilenet(len(CLASSES), pre_entraine)
    return PetitCNN(len(CLASSES))


def sauver_modele(chemin, modele, nom, seuil):
    """Sauvegarde poids (sur CPU) + nom + classes + seuil + versions dans un seul fichier.

    Les poids sont copies sur CPU avant la sauvegarde: un modele entraine sur le GPU de
    Colab se recharge ainsi sur un PC sans GPU.
    """
    poids_cpu = {cle: valeur.detach().cpu() for cle, valeur in modele.state_dict().items()}
    torch.save({"nom": nom, "poids": poids_cpu, "classes": CLASSES, "seuil": float(seuil),
                "version_torch": str(torch.__version__), "version_torchvision": str(torchvision.__version__)}, chemin)


def charger_modele(chemin):
    """Recharge un modele sauvegarde, en mode evaluation, sur CPU. Renvoie (modele, classes, seuil)."""
    # map_location="cpu": les tenseurs sont charges en memoire CPU, meme sans GPU sur la machine
    contenu = torch.load(chemin, map_location="cpu")
    # pre_entraine=False: inutile de telecharger les poids ImageNet, on charge les notres juste apres
    modele = creer_modele(contenu["nom"], pre_entraine=False)
    modele.load_state_dict(contenu["poids"])
    modele.eval()
    return modele, contenu["classes"], contenu["seuil"]
