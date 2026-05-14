# PHOTOCL Binary ViT Image Captioning Pipeline

Professional image analysis pipeline for validating whether an uploaded image is a real photo, generating an automatic caption, and optionally reformulating that caption with a local LLM.

The project combines a fine-tuned Vision Transformer classifier, a BLIP image captioning model, and an optional Ollama-compatible language model interface inside a Streamlit application.

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Pipeline Architecture](#pipeline-architecture)
- [Model Details](#model-details)
- [Requirements](#requirements)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [Using the Application](#using-the-application)
- [Training and Experimentation Notebooks](#training-and-experimentation-notebooks)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Recommended Improvements](#recommended-improvements)

## Overview

This project implements a two-stage computer vision and language pipeline:

1. A binary Vision Transformer classifier determines whether an uploaded image belongs to the `Photo` class or to another visual category.
2. If the image is accepted as a photo, a BLIP captioning model generates a natural-language description.
3. Optionally, the generated caption can be rewritten in a selected language using a local LLM exposed through an OpenAI-compatible Ollama API.

The main application is implemented in `interface_v0.py` using Streamlit.

## Key Features

- Binary image classification using a fine-tuned ViT model.
- Supports `Photo` versus non-photo categories such as painting, schematics, sketch, and text.
- Automatic image caption generation with `Salesforce/blip-image-captioning-base`.
- Optional caption reformulation through a local Ollama model.
- GPU acceleration when CUDA is available.
- Streamlit web interface for image upload and interactive execution.
- YAML-based training and model configuration.

## Project Structure

```text
.
|-- README.md
|-- interface_v0.py
|-- config_phase1_vit.yaml
|-- config_phase1_vit (1).yaml
|-- best_vit_binary.pt
|-- Phase1_PHOTOCL_ViT_binary.ipynb
|-- vit_consomer.ipynb
|-- interface.ipynb
|-- essai.ipynb
|-- axios.png
|-- cars.png
|-- cr7.jpg
|-- fusil.jpg
|-- sample image files
`-- screen recording file
```

### Important Files

| File | Description |
| --- | --- |
| `interface_v0.py` | Main Streamlit application for classification, captioning, and optional reformulation. |
| `best_vit_binary.pt` | Trained ViT checkpoint used by the application. |
| `config_phase1_vit.yaml` | Training configuration for the ViT binary classifier. |
| `Phase1_PHOTOCL_ViT_binary.ipynb` | Colab-oriented notebook for training the binary classifier. |
| `vit_consomer.ipynb` | Notebook for loading and testing the trained ViT checkpoint. |
| `interface.ipynb` | Early Streamlit/interface experimentation notebook. |
| `*.jpg`, `*.png` | Sample images used for testing and demonstration. |

## Pipeline Architecture

```text
Uploaded image
     |
     v
PIL image preprocessing
     |
     v
Vision Transformer binary classifier
     |
     +-- Not Photo -> reject image
     |
     +-- Photo -> BLIP caption generation
                    |
                    v
              Raw English caption
                    |
                    +-- Optional LLM reformulation
                    |
                    v
              Final displayed caption
```

## Model Details

### Binary Classification Model

The classifier is built with `timm` and uses:

- Model family: Vision Transformer
- Architecture: `vit_base_patch16_224`
- Input size: `224 x 224`
- Output: single binary logit
- Positive class: `Photo`
- Decision threshold: `0.5`
- Checkpoint file: `best_vit_binary.pt`

The training configuration defines the original class groups as:

```yaml
class_names: ["Photo", "Painting", "Schematics", "Sketch", "Text"]
positive_class: "Photo"
```

The application loads the checkpoint, reconstructs the ViT architecture from the saved configuration, applies the same image transform, and returns:

- `pred = 1`: image accepted as a photo
- `pred = 0`: image rejected as non-photo
- `prob`: sigmoid probability score for the positive class

### Captioning Model

Accepted images are passed to:

```text
Salesforce/blip-image-captioning-base
```

The model generates a short raw English caption from the uploaded image.

### Optional LLM Reformulation

When enabled from the Streamlit sidebar, the raw caption is sent to a local LLM through an OpenAI-compatible Ollama endpoint:

```text
http://localhost:11434/v1
```

The default model name in the application is:

```text
llama3.1
```

This step rewrites the caption in the language selected by the user.

## Requirements

Recommended environment:

- Python 3.10 or newer
- CUDA-compatible GPU recommended, but CPU execution is supported
- Internet access for the first BLIP model download from Hugging Face
- Optional: Ollama running locally for caption reformulation

Python packages used by the project:

```text
streamlit
pillow
torch
torchvision
timm
transformers
openai
pyyaml
scikit-learn
matplotlib
```

`scikit-learn`, `pyyaml`, and `matplotlib` are mainly used by the notebooks and training workflow.

## Installation

From the project directory:

```powershell
cd C:\zoubeir
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
pip install streamlit pillow torch torchvision timm transformers openai pyyaml scikit-learn matplotlib
```

If you use a CUDA GPU, install the PyTorch build that matches your CUDA version from the official PyTorch installation instructions.

## Running the Application

Start the Streamlit interface:

```powershell
streamlit run interface_v0.py
```

Streamlit will display a local URL similar to:

```text
http://localhost:8501
```

Open that URL in your browser to use the application.

## Using the Application

1. Upload a `.jpg`, `.jpeg`, or `.png` image.
2. Use the sidebar to choose whether to enable LLM reformulation.
3. If reformulation is enabled, enter the target language, for example `francais`, `anglais`, or `arabe`.
4. Click `Lancer le pipeline`.
5. Review the classifier result, generated caption, and optional rewritten caption.

If the image is classified as non-photo, the pipeline stops before caption generation.

## Training and Experimentation Notebooks

### `Phase1_PHOTOCL_ViT_binary.ipynb`

Main training notebook for Phase 1. It trains a Vision Transformer classifier to distinguish:

- `Photo`: positive class
- `Painting`, `Schematics`, `Sketch`, `Text`: negative classes

The notebook is designed for Google Colab and includes steps for:

- Installing dependencies
- Mounting Google Drive
- Loading the YAML configuration
- Preparing the dataset
- Splitting data into train, validation, and test sets
- Training the ViT model
- Saving the best checkpoint

### `vit_consomer.ipynb`

Checkpoint consumption and inference notebook. It loads `best_vit_binary.pt`, rebuilds the ViT model, applies the correct preprocessing transform, and tests predictions on local images.

### `interface.ipynb`

Early interface notebook used to prototype image upload and captioning behavior with Streamlit.

### `essai.ipynb`

Experimental notebook used during development.

## Configuration

The main configuration file is `config_phase1_vit.yaml`.

Key values:

```yaml
project:
  name: "PHOTOCL_binary_vit"
  seed: 42

data:
  img_size: 224
  train_ratio: 0.80
  val_ratio: 0.10
  test_ratio: 0.10
  batch_size: 32

model:
  name: "vit_base_patch16_224"
  pretrained: true
  num_classes: 1

train:
  epochs: 8
  optimizer: "adamw"
  lr: 0.0001
  weight_decay: 0.05
  mixed_precision: true
```

The checkpoint stores its own configuration, and `interface_v0.py` reads that configuration directly when rebuilding the model.

## Troubleshooting

### `best_vit_binary.pt` not found

Make sure the checkpoint file is located in the same directory as `interface_v0.py`.

### BLIP model download is slow

The captioning model is downloaded from Hugging Face the first time it is used. After the first download, it is usually loaded from the local cache.

### Ollama reformulation fails

Check that Ollama is running and that the selected model exists locally:

```powershell
ollama list
ollama run llama3.1
```

The application expects the Ollama OpenAI-compatible API at:

```text
http://localhost:11434/v1
```

### CPU execution is slow

The ViT classifier and BLIP captioning model can run on CPU, but inference may be slow. A CUDA GPU is recommended for a better user experience.

### Encoding issues in the interface text

Some French UI strings in `interface_v0.py` appear to contain encoding artifacts. If needed, save the file as UTF-8 and replace the affected labels with clean French text.

## Recommended Improvements

- Add a `requirements.txt` file for reproducible dependency installation.
- Load the BLIP captioning model once at application startup instead of reloading it on each caption request.
- Add clear evaluation metrics from the training notebook to this README.
- Add unit tests for model loading and prediction preprocessing.
- Move model paths and threshold values into a dedicated configuration file.
- Add error handling for missing Ollama, missing checkpoint files, and unavailable Hugging Face downloads.
- Add a `.gitignore` file for notebooks checkpoints, virtual environments, and generated cache files.
