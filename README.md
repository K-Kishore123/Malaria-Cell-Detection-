# Malaria Cell Detection

A reproducible TensorFlow image-classification project for distinguishing parasitized from uninfected cell images. This repository contains the training and inference pipeline; it does not include copyrighted or large image datasets or claim pretrained performance.

## Dataset
Use the NIH malaria cell image dataset. Download it from the official NIH/NLM source or its linked public hosting, then arrange files as:

```
data/cell_images/Parasitized/
data/cell_images/Uninfected/
```

Do not commit the dataset. See `.gitignore`.

## Setup
```bash
python -m venv .venv
# activate the environment, then:
pip install -r requirements.txt
python -m src.train --data-dir data/cell_images --epochs 5
python -m src.predict --model models/malaria_cnn.keras --image path/to/cell.png
```

Training creates a held-out validation split and saves the model. Review class balance and validation metrics before using the model. This is an educational screening prototype, not a medical diagnostic system.
