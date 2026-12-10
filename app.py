"""Interface web locale (Gradio): webcam ou fichier -> reponse et probabilites.

Lancement: python app.py   puis ouvrir http://127.0.0.1:7860
Appelle exactement la meme fonction `predire` que predire.py.
"""

import gradio as gr
from PIL import ImageOps

from predire import MODELE_PAR_DEFAUT, predire
from src.modeles import charger_modele

MODELE, CLASSES, SEUIL = charger_modele(MODELE_PAR_DEFAUT)


def analyser(image):
    """Recoit l'image de Gradio (PIL) et renvoie le message et les probabilites."""
    if image is None:
        return "Aucune image", {}
    image = ImageOps.exif_transpose(image).convert("RGB")
    return predire(image, MODELE, CLASSES, SEUIL)


demo = gr.Interface(
    fn=analyser,
    inputs=gr.Image(sources=["webcam", "upload"], type="pil", label="Photo du billet"),
    outputs=[gr.Textbox(label="Reponse"), gr.Label(num_top_classes=6, label="Probabilites")],
    title="Reconnaissance de billets FCFA (BCEAO)",
    description=f"Seuil de confiance: {SEUIL:.2f}. En dessous, ou si aucun billet: 'Reprends la photo'.",
)

if __name__ == "__main__":
    demo.launch()
