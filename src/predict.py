"""Run single-image inference with a trained malaria classifier."""
import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/malaria_cnn.keras")
    p.add_argument("--image", required=True)
    p.add_argument("--size", type=int, default=128)
    a = p.parse_args()
    model = tf.keras.models.load_model(a.model)
    image = tf.keras.utils.load_img(a.image, target_size=(a.size, a.size))
    x = tf.keras.utils.img_to_array(image)[None, ...]
    probs = model.predict(x, verbose=0)[0]
    labels_file = Path(a.model).parent / "classes.txt"
    labels = labels_file.read_text(encoding="utf-8").splitlines() if labels_file.exists() else [str(i) for i in range(len(probs))]
    idx = int(np.argmax(probs))
    print({"predicted_class": labels[idx], "confidence": round(float(probs[idx]), 4)})
    print("Educational output only; not a clinical diagnosis.")

if __name__ == "__main__":
    main()
