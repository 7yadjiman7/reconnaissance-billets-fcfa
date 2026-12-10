"""Pretraitement commun a l'entrainement, a l'evaluation et a la prediction."""

from PIL import Image, ImageOps
from torchvision import transforms

# Taille d'entree attendue par MobileNetV3 (et utilisee aussi pour le petit CNN)
TAILLE = 224

# Moyenne et ecart-type des canaux R, V, B calcules sur ImageNet.
# Le modele pre-entraine a appris avec des images normalisees ainsi :
# il faut lui donner des images dans la meme echelle.
MOYENNE_IMAGENET = [0.485, 0.456, 0.406]
ECART_TYPE_IMAGENET = [0.229, 0.224, 0.225]


def charger_image(chemin):
    """Ouvre une image, corrige son orientation EXIF et la convertit en RGB."""
    image = Image.open(chemin)
    # Un telephone enregistre souvent la photo "couchee" avec une balise EXIF
    # qui indique la rotation a appliquer. exif_transpose applique cette rotation.
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def transformation_evaluation():
    """Transformation fixe (sans hasard) pour la validation, le test et la prediction."""
    return transforms.Compose([
        transforms.Resize((TAILLE, TAILLE)),
        transforms.ToTensor(),
        transforms.Normalize(MOYENNE_IMAGENET, ECART_TYPE_IMAGENET),
    ])


def transformation_entrainement():
    """Transformation aleatoire legere appliquee a chaque epoque (pas de miroir)."""
    return transforms.Compose([
        transforms.RandomResizedCrop(TAILLE, scale=(0.7, 1.0)),
        transforms.RandomRotation(30),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.03),
        transforms.ToTensor(),
        transforms.Normalize(MOYENNE_IMAGENET, ECART_TYPE_IMAGENET),
    ])


def image_vers_tenseur(image):
    """Transforme une image PIL en tenseur de forme (1, 3, 224, 224) pret pour le modele."""
    tenseur = transformation_evaluation()(image)
    return tenseur.unsqueeze(0)  # ajoute la dimension "lot" (batch) de taille 1
