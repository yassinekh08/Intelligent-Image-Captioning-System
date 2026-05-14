import os
from typing import List, Optional, Tuple
from abc import ABC

import streamlit as st
from PIL import Image
import torch
import timm
import torch.nn as nn
from torchvision import transforms

from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
)

try:
    import openai
except Exception:
    openai = None


# ==========================
# Base LLM Client
# ==========================
class BaseLLMClient(ABC):
    """Client de base pour appeler un modèle LLM local (Ollama)."""

    def __init__(self, model: str, temperature: float = 0.1):
        self._model = model
        self._temperature = temperature
        self._client = openai.OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

    def generate_prompt(self, context: str, language: str = "fr") -> str:
        """Crée le prompt envoyé au LLM."""
        return f"""
You are an expert image captioner. Rewrite the following caption in {language} in a single, concise, and elegant sentence. 
Avoid literal word-for-word translation. Capture the **visual content**, context, and essence of the scene. 
Do not repeat words unnecessarily. Return only the rewritten caption in quotes, without explanations, notes, or extra text.

Original caption: {context}
Example output: "Un chien s'amuse dans le parc"
"""

    def call_llm(self, prompt: str) -> str:
        """Appel à l’API LLM."""
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self._temperature,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"LLM API call failed: {e}")
            return ""


# ==========================
# Vision Transformer utils
# ==========================
def load_vit_checkpoint(ckpt_path="best_vit_binary.pt", device="cpu"):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["cfg"]
    model_name = cfg["model"]["name"]

    model = timm.create_model(
        model_name,
        pretrained=False,
        num_classes=cfg["model"]["num_classes"],
        drop_rate=cfg["model"]["drop_rate"],
        drop_path_rate=cfg["model"]["drop_path_rate"]
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()

    img_size = cfg["data"]["img_size"]
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    ])

    return model, transform, cfg


@torch.no_grad()
def predict_image(img: Image.Image, transform, model, device, threshold=0.5):
    """Prend une image PIL directement (pas un fichier)."""
    x = transform(img).unsqueeze(0).to(device)
    logits = model(x)
    prob = torch.sigmoid(logits).item()
    pred = int(prob >= threshold)
    return pred, prob


# ==========================
# Captioning model
# ==========================
@torch.no_grad()
def generate_caption(image: Image.Image, max_new_tokens=40):
    """Génère une légende brute en anglais à partir d'une image PIL."""
    processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = AutoModelForImageTextToText.from_pretrained("Salesforce/blip-image-captioning-base")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device).eval()
    inputs = processor(images=image, return_tensors="pt").to(device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        num_beams=5
    )
    return processor.decode(output_ids[0], skip_special_tokens=True)


# ==========================
# Streamlit app
# ==========================
def main():
    st.set_page_config(page_title="Captioning pipeline", layout="centered")

    st.title("🖼️ Pipeline : upload → classification → caption → reformulation")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    st.write(f"**Device détecté :** {device}")

    uploaded_file = st.file_uploader("Dépose une image (jpg/png)", type=["jpg", "jpeg", "png"])

    st.sidebar.header("Options")
    with st.sidebar:
        use_openai = st.checkbox("Utiliser OpenAI/Ollama pour la reformulation")
        refine_language = st.text_input("Langue de reformulation (ex: français, arabe, anglais)", value="français")

    if uploaded_file is None:
        st.info("🪄 Téléversez une image pour commencer")
        st.stop()

    # Charger le modèle ViT
    vit_model, vit_transform, vit_cfg = load_vit_checkpoint("best_vit_binary.pt", device)
    img = Image.open(uploaded_file).convert("RGB")

    if st.button("🚀 Lancer le pipeline"):
        with st.spinner("Analyse de l'image..."):
            pred, prob = predict_image(img, vit_transform, vit_model, device)

        if pred == 0:
            st.error("❌ L'image ne semble pas être une photo pertinente.")
            return

        st.success(f"✅ Image reconnue comme photo (proba = {prob:.2f})")

        with st.spinner("🧠 Génération de la légende..."):
            raw_caption = generate_caption(img)
            st.write(f"**Légende brute :** {raw_caption}")

        if use_openai:
            with st.spinner("✍️ Reformulation via LLM..."):
                llm_client = BaseLLMClient(model="llama3.1", temperature=0.7)
                prompt = llm_client.generate_prompt(context=raw_caption, language=refine_language)
                llm_response = llm_client.call_llm(prompt)
                st.write(f"**Légende reformulée ({refine_language}) :** {llm_response}")
        else:
            st.info("Reformulation désactivée.")


if __name__ == "__main__":
    main()
