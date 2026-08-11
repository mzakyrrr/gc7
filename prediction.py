"""Prediction helpers for the Streamlit deployment."""

from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image


def load_trained_model(model_path):
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan di '{model_path}'. Pastikan "
            "'best_vehicle_classifier.keras' ada satu folder dengan app.py."
        )

    if model_path.stat().st_size == 0:
        raise RuntimeError(
            f"File model di '{model_path}' berukuran 0 byte (kosong/rusak). "
            "Upload ulang file .keras aslinya (jangan lewat git LFS pointer "
            "atau copy-paste teks)."
        )

    try:
        # compile=False: we only need inference, not the optimizer state.
        # This avoids failures caused by minor Keras version mismatches
        # between the training environment and the deployment environment.
        return tf.keras.models.load_model(model_path, compile=False)
    except Exception as exc:  # noqa: BLE001 - we re-raise with more context
        raise RuntimeError(
            "Gagal memuat model dari file .keras. Kemungkinan penyebab: "
            "(1) file corrupt saat upload/clone, (2) versi TensorFlow di "
            "server berbeda dari saat training, atau (3) file bukan format "
            f"Keras v3 (.keras) yang valid. Detail error asli: {exc}"
        ) from exc


def preprocess_image(image, image_size):
    """Convert a PIL image into normalized model input."""
    rgb_image = image.convert("RGB")
    resized_image = rgb_image.resize(image_size)
    image_array = np.asarray(resized_image, dtype=np.float32) / 255.0
    return np.expand_dims(image_array, axis=0)


def predict_image(model, image, class_names, image_size):
    """Return predicted label, confidence, and class probabilities."""
    image_batch = preprocess_image(image, image_size)
    probabilities = model.predict(image_batch, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))
    predicted_label = class_names[predicted_index]
    confidence = float(probabilities[predicted_index])
    return predicted_label, confidence, probabilities


def render_prediction(model, class_names, image_size):
    """Render the prediction section of the dashboard."""
    st.subheader("🔮 Prediction")
    uploaded_file = st.file_uploader(
        "Pilih gambar JPG, JPEG, atau PNG",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is None:
        return

    uploaded_image = Image.open(uploaded_file)
    st.image(uploaded_image, caption="Uploaded Image", width=500)

    predicted_label, confidence, probabilities = predict_image(
        model,
        uploaded_image,
        class_names,
        image_size
    )

    st.success(
        f"Prediction: {predicted_label.title()} | "
        f"Confidence: {confidence:.2%}"
    )

    probability_data = {
        class_name.title(): float(probability)
        for class_name, probability in zip(class_names, probabilities)
    }
    st.bar_chart(probability_data)

    if confidence < 0.60:
        st.warning(
            "Confidence rendah. Gambar mungkin ambigu atau berada di luar "
            "cakupan data training."
        )
