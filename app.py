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


st.title("Vehicle Image Classification")
st.caption("CNN multiclass classifier: Car, Plane, and Train")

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
        "Prediction",
        "EDA"
    ]
)

if page == "EDA":
    show_eda()

else:
    st.header("Model Prediction")

    try:
        (
            model,
            class_names,
            metadata
        ) = get_model_artifacts()

    except FileNotFoundError as error:
        st.error(str(error))
        st.warning(
            """
            Pastikan tiga file berikut tersedia:
            `best_vehicle_cnn.keras`, `class_names.json`,
            dan `model_metadata.json`.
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
        st.info("Upload satu gambar untuk menjalankan prediction.")

    else:
        image = Image.open(uploaded_file)

        result = predict_image(
            model=model,
            image=image,
            class_names=class_names,
            metadata=metadata
        )

        left_column, right_column = st.columns([1, 1])

        with left_column:
            st.subheader("Input Image")
            st.image(
                image,
                use_container_width=True
            )

        with right_column:
            st.subheader("Prediction Result")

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

        st.divider()
        st.subheader("Prediction Visualization")

        st.write(
            """
            Gunakan pilihan grafik di bawah untuk melihat hasil prediksi
            dari beberapa sudut pandang.
            """
        )

        chart_option = st.selectbox(
            "Pilih jenis visualisasi",
            [
                "Class Probability",
                "Top-1 vs Top-2",
                "Confidence vs Uncertainty"
            ]
        )

        probability_df = pd.DataFrame(
            {
                "Class": [
                    class_name.title()
                    for class_name in result["probabilities"].keys()
                ],
                "Probability": list(
                    result["probabilities"].values()
                )
            }
        )

        if chart_option == "Class Probability":
            st.markdown("#### Probability Distribution per Class")

            sorted_probability_df = (
                probability_df
                .sort_values(
                    "Probability",
                    ascending=False
                )
                .set_index("Class")
            )

            st.bar_chart(
                sorted_probability_df
            )

            st.caption(
                """
                Grafik menunjukkan probabilitas yang diberikan model
                untuk seluruh class. Bar tertinggi merupakan class
                yang dipilih sebagai hasil prediction.
                """
            )

        elif chart_option == "Top-1 vs Top-2":
            st.markdown("#### Top-1 vs Top-2 Prediction")

            top_two_df = (
                probability_df
                .sort_values(
                    "Probability",
                    ascending=False
                )
                .head(2)
                .set_index("Class")
            )

            st.bar_chart(
                top_two_df
            )

            st.metric(
                "Probability Margin",
                f"{result['margin']:.2%}"
            )

            st.caption(
                """
                Grafik hanya membandingkan dua class dengan probabilitas
                tertinggi. Semakin besar jarak antara keduanya, semakin
                tegas keputusan model.
                """
            )

        else:
            st.markdown("#### Confidence vs Uncertainty")

            uncertainty = (
                1.0
                - result["confidence"]
            )

            confidence_df = pd.DataFrame(
                {
                    "Metric": [
                        "Confidence",
                        "Uncertainty"
                    ],
                    "Value": [
                        result["confidence"],
                        uncertainty
                    ]
                }
            ).set_index("Metric")

            st.bar_chart(
                confidence_df
            )

            st.caption(
                """
                Confidence merupakan probabilitas class yang dipilih model,
                sedangkan uncertainty dihitung sebagai 1 - confidence.
                Visualisasi ini membantu melihat seberapa yakin model
                terhadap prediction yang dihasilkan.
                """
            )

        st.subheader("Probability Details")

        display_probability_df = (
            probability_df
            .sort_values(
                "Probability",
                ascending=False
            )
            .reset_index(drop=True)
        )

        st.dataframe(
            display_probability_df.assign(
                Probability=lambda dataframe:
                dataframe["Probability"].map(
                    lambda value: f"{value:.2%}"
                )
            ),
            hide_index=True,
            use_container_width=True
        )

        st.subheader("Prediction Insight")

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

        else:
            st.info(
                "Margin antara dua class teratas cukup jelas, "
                "sehingga model memiliki pemisahan prediction yang baik."
            )

        st.caption(
            """
            Catatan: model hanya mengenali Car, Plane, dan Train.
            Gambar di luar ketiga kategori tersebut tetap akan diprediksi
            sebagai salah satu class yang tersedia.
            """
        )
