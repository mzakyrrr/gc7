"""Streamlit web application untuk Vehicle Image Classification."""

import pandas as pd
import streamlit as st
from PIL import Image

from eda import show_eda
from prediction import (
    load_model_artifacts,
    predict_image
)


st.set_page_config(
    page_title="Vehicle CNN Classifier",
    page_icon="🚗",
    layout="wide"
)


@st.cache_resource
def get_model_artifacts():
    """Memuat model sekali agar tidak reload setiap interaksi Streamlit."""
    return load_model_artifacts()


st.title(
    "Vehicle Image Classification"
)

st.caption(
    "CNN multiclass classifier: Car, Plane, and Train"
)

st.write(
    """
    Web application ini menggunakan model CNN terbaik dari tahap model
    improvement untuk mengklasifikasikan gambar kendaraan ke dalam tiga class:
    **Car**, **Plane**, atau **Train**.
    """
)

page = st.sidebar.radio(
    "Navigation",
    [
        "EDA",
        "Prediction"
    ]
)

if page == "EDA":
    show_eda()

else:
    st.header(
        "Model Prediction"
    )

    try:
        (
            model,
            class_names,
            metadata
        ) = get_model_artifacts()

    except FileNotFoundError as error:
        st.error(
            str(error)
        )

        st.warning(
            """
            Pastikan tiga file berikut berada di folder `deployment`:
            `best_vehicle_cnn.keras`, `class_names.json`, dan
            `model_metadata.json`.
            """
        )

        st.stop()

    st.write(
        f"""
        **Input size:** {metadata['image_width']} ×
        {metadata['image_height']} × 3

        **Classes:** {", ".join(
            class_name.title()
            for class_name in class_names
        )}
        """
    )

    uploaded_file = st.file_uploader(
        "Upload gambar kendaraan",
        type=[
            "jpg",
            "jpeg",
            "png",
            "bmp",
            "webp"
        ]
    )

    if uploaded_file is None:
        st.info(
            "Upload satu gambar untuk menjalankan prediction."
        )

    else:
        image = Image.open(
            uploaded_file
        )

        left_column, right_column = st.columns(
            [1, 1]
        )

        with left_column:
            st.subheader(
                "Input Image"
            )

            st.image(
                image,
                use_container_width=True
            )

        result = predict_image(
            model=model,
            image=image,
            class_names=class_names,
            metadata=metadata
        )

        with right_column:
            st.subheader(
                "Prediction Result"
            )

            st.metric(
                "Predicted Class",
                result["label"].title()
            )

            st.metric(
                "Confidence",
                f"{result['confidence']:.2%}"
            )

            st.metric(
                "Top-1 vs Top-2 Margin",
                f"{result['margin']:.2%}"
            )

        st.subheader(
            "Class Probabilities"
        )

        probability_df = pd.DataFrame(
            {
                "Class": [
                    class_name.title()
                    for class_name
                    in result["probabilities"].keys()
                ],
                "Probability": list(
                    result["probabilities"].values()
                )
            }
        )

        st.bar_chart(
            probability_df.set_index(
                "Class"
            )
        )

        st.dataframe(
            probability_df.assign(
                Probability=lambda dataframe:
                dataframe["Probability"].map(
                    lambda value: f"{value:.2%}"
                )
            ),
            hide_index=True,
            use_container_width=True
        )

        if result["confidence"] >= 0.80:
            st.success(
                "Model memiliki confidence tinggi pada prediction ini."
            )

        elif result["confidence"] >= 0.60:
            st.warning(
                "Confidence berada pada tingkat sedang. "
                "Hasil sebaiknya tetap diperiksa secara visual."
            )

        else:
            st.warning(
                "Confidence rendah. Gambar mungkin ambigu atau berbeda "
                "dari distribusi data training."
            )

        if result["margin"] < 0.10:
            st.info(
                "Probabilitas dua class teratas berdekatan. "
                "Model masih cukup ragu membedakan kedua class tersebut."
            )

        st.caption(
            """
            Catatan: model hanya mengenali Car, Plane, dan Train.
            Gambar di luar ketiga kategori tersebut tetap akan diprediksi
            sebagai salah satu class yang tersedia.
            """
        )
