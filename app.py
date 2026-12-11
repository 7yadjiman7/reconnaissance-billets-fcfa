"""Interface web locale (Gradio): webcam ou fichier -> reponse et probabilites.

Lancement: python app.py   puis ouvrir http://127.0.0.1:7860
           python app.py --sans-tta   (une seule passe, sans les 4 rotations)
Appelle exactement la meme fonction `predire` que predire.py.
"""

import argparse

import gradio as gr
from PIL import ImageOps

from predire import MODELE_PAR_DEFAUT, predire
from src.modeles import charger_modele

MODELE, CLASSES, SEUIL = charger_modele(MODELE_PAR_DEFAUT)
TTA = True  # moyenne sur 4 rotations, comme predire.py (desactivee par --sans-tta)


def analyser(image):
    """Recoit l'image de Gradio (PIL) et renvoie le message et les probabilites."""
    if image is None:
        return "Aucune image", {}
    image = ImageOps.exif_transpose(image).convert("RGB")
    return predire(image, MODELE, CLASSES, SEUIL, TTA)


demo = gr.Interface(
    fn=analyser,
    inputs=gr.Image(sources=["webcam", "upload"], type="pil", label="Photo du billet"),
    outputs=[gr.Textbox(label="Reponse"), gr.Label(num_top_classes=6, label="Probabilites")],
    title="Reconnaissance de billets FCFA (BCEAO)",
    description=f"Seuil de confiance: {SEUIL:.2f}. En dessous, ou si aucun billet: 'Reprends la photo'.",
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interface web de reconnaissance de billets")
    parser.add_argument("--sans-tta", dest="sans_tta", action="store_true", help="desactive la TTA")
    TTA = not parser.parse_args().sans_tta
    demo.launch()
