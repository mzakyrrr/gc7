"""Helper untuk preprocessing dan prediction model CNN."""

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "best_vehicle_classifier.keras"
CLASS_NAMES_PATH = ARTIFACT_DIR / "class_names.json"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"

def load_model_artifacts():
    """Memuat model CNN, class names, dan metadata preprocessing."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Class names tidak ditemukan: {CLASS_NAMES_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata tidak ditemukan: {METADATA_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    with open(
        CLASS_NAMES_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        class_names = json.load(file)

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    return (
        model,
        class_names,
        metadata
    )


def preprocess_image(
    image,
    metadata
):
    """Mengubah PIL Image menjadi batch input sesuai preprocessing training."""

    image_width = int(
        metadata["image_width"]
    )

    image_height = int(
        metadata["image_height"]
    )

    # Memastikan gambar selalu memiliki tiga channel.
    image = image.convert(
        "RGB"
    )

    # PIL menggunakan urutan width, height.
    image = image.resize(
        (
            image_width,
            image_height
        )
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # Sama seperti notebook modeling: pixel / 255.
    image_array = (
        image_array
        / 255.0
    )

    image_batch = np.expand_dims(
        image_array,
        axis=0
    )

    return image_batch


def predict_image(
    model,
    image,
    class_names,
    metadata
):
    """Menghasilkan prediction, confidence, probabilitas, dan margin."""

    image_batch = preprocess_image(
        image,
        metadata
    )

    probabilities = model.predict(
        image_batch,
        verbose=0
    )[0]

    predicted_index = int(
        np.argmax(probabilities)
    )

    predicted_label = class_names[
        predicted_index
    ]

    confidence = float(
        probabilities[predicted_index]
    )

    sorted_probabilities = sorted(
        zip(
            class_names,
            probabilities
        ),
        key=lambda item: item[1],
        reverse=True
    )

    top_1_probability = float(
        sorted_probabilities[0][1]
    )

    top_2_probability = float(
        sorted_probabilities[1][1]
    )

    probability_margin = (
        top_1_probability
        - top_2_probability
    )

    probability_dict = {
        class_name: float(probability)
        for class_name, probability
        in zip(
            class_names,
            probabilities
        )
    }

    return {
        "label": predicted_label,
        "confidence": confidence,
        "probabilities": probability_dict,
        "margin": probability_margin
    }
