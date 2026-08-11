"""Streamlit web application for vehicle image classification."""

import json
from pathlib import Path

import streamlit as st

from eda import render_eda
from prediction import load_trained_model, render_prediction

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_vehicle_classifier.keras"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"
METADATA_PATH = BASE_DIR / "model_metadata.json"

st.set_page_config(
    page_title="Vehicle Image Classifier",
    page_icon="🚆",
    layout="wide"
)


@st.cache_resource
def load_artifacts():
    """Load model and metadata once for the Streamlit session."""
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    model = load_trained_model(MODEL_PATH)

    return model, class_names, metadata


st.title("Vehicle Image Classification")
st.write(
    "Aplikasi ini mengklasifikasikan gambar ke dalam tiga class: "
    "**Car, Plane, dan Train**."
)

try:
    model, class_names, metadata = load_artifacts()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()
except RuntimeError as error:
    st.error(str(error))
    st.stop()
except Exception as error:  # noqa: BLE001 - surface anything unexpected too
    st.error("Terjadi error tak terduga saat memuat artifact model/metadata.")
    with st.expander("Detail error (untuk debugging)"):
        st.exception(error)
    st.stop()

image_size = (
    int(metadata["image_width"]),
    int(metadata["image_height"])
)

# --- Project Overview ---
st.subheader("Project Overview")
st.write(
    "Model dibangun menggunakan TensorFlow CNN untuk membantu kategorisasi "
    "awal gambar kendaraan."
)
st.info(
    "Model hanya mengenali car, plane, dan train. Objek di luar class "
    "tersebut tidak dapat diprediksi secara valid."
)
with st.expander("Lihat model metadata"):
    st.json(metadata)

st.divider()

# --- EDA (di atas) ---
render_eda()

st.divider()

# --- Prediction (di bawah) ---
render_prediction(model, class_names, image_size)
