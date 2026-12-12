"""Train a compact CNN on a folder-per-class malaria cell dataset."""
import argparse
from pathlib import Path
import tensorflow as tf

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/cell_images")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--output", default="models/malaria_cnn.keras")
    a = p.parse_args()
    root = Path(a.data_dir)
    if not root.exists() or not any(root.iterdir()):
        raise SystemExit(f"Dataset folder is empty or missing: {root}")
    train = tf.keras.utils.image_dataset_from_directory(
        root, validation_split=.2, subset="training", seed=42,
        image_size=(a.image_size, a.image_size), batch_size=a.batch_size)
    val = tf.keras.utils.image_dataset_from_directory(
        root, validation_split=.2, subset="validation", seed=42,
        image_size=(a.image_size, a.image_size), batch_size=a.batch_size)
    classes = train.class_names
    autotune = tf.data.AUTOTUNE
    train = train.cache().shuffle(1000).prefetch(autotune)
    val = val.cache().prefetch(autotune)
    model = tf.keras.Sequential([
        tf.keras.layers.Input((a.image_size, a.image_size, 3)),
        tf.keras.layers.Rescaling(1./255),
        tf.keras.layers.Conv2D(32, 3, activation="relu"), tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu"), tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, 3, activation="relu"), tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(.3), tf.keras.layers.Dense(len(classes), activation="softmax")])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train, validation_data=val, epochs=a.epochs)
    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True); model.save(out)
    (out.parent / "classes.txt").write_text("\n".join(classes), encoding="utf-8")
    print("Saved model:", out, "| classes:", classes)

if __name__ == "__main__":
    main()
