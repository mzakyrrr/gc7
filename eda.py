"""Interactive EDA content untuk deployment Vehicle Image Classification."""

import pandas as pd
import streamlit as st


def show_eda():
    """Menampilkan EDA dan hasil modeling dalam bentuk visual interaktif."""

    st.header("Exploratory Data Analysis")

    st.write(
        """
        Dataset terdiri dari tiga class kendaraan, yaitu **Car**, **Plane**,
        dan **Train**. Pada proses modeling, gambar diperiksa terlebih dahulu,
        kemudian seluruh input distandarkan menjadi **160 × 160 × 3** sebelum
        digunakan oleh CNN.
        """
    )

    st.info(
        "Input model: 160 × 160 piksel, RGB 3 channel, "
        "dengan normalisasi pixel dari 0–255 menjadi 0–1."
    )

    st.divider()

    st.subheader("Interactive Visualization")

    visualization_option = st.selectbox(
        "Pilih visualisasi yang ingin ditampilkan",
        [
            "Data Split",
            "Model Performance Comparison",
            "Validation vs Test Performance",
            "Test Prediction Distribution"
        ]
    )

    # =========================================================
    # 1. DATA SPLIT
    # =========================================================

    if visualization_option == "Data Split":
        st.markdown("#### Train, Validation, dan Test Split")

        split_df = pd.DataFrame(
            {
                "Subset": [
                    "Train",
                    "Validation",
                    "Test"
                ],
                "Percentage": [
                    70,
                    15,
                    15
                ]
            }
        )

        st.bar_chart(
            split_df.set_index("Subset")
        )

        st.dataframe(
            split_df.assign(
                Percentage=lambda dataframe:
                dataframe["Percentage"].map(
                    lambda value: f"{value}%"
                )
            ),
            hide_index=True,
            use_container_width=True
        )

        st.markdown(
            """
            **Insight:** Dataset dibagi secara stratified menjadi **70% train,
            15% validation, dan 15% test**. Train set digunakan untuk proses
            pembelajaran model, validation set digunakan untuk memantau performa
            selama training dan membandingkan arsitektur, sedangkan test set hanya
            digunakan pada evaluasi akhir. Stratified split membantu menjaga
            proporsi ketiga class agar tetap konsisten pada setiap subset.
            """
        )

    # =========================================================
    # 2. MODEL PERFORMANCE COMPARISON
    # =========================================================

    elif visualization_option == "Model Performance Comparison":
        st.markdown("#### Validation Accuracy antar Model")

        model_df = pd.DataFrame(
            {
                "Model": [
                    "Baseline CNN",
                    "Improvement CNN A",
                    "Improvement CNN B"
                ],
                "Validation Accuracy": [
                    93.33,
                    73.33,
                    91.11
                ]
            }
        )

        st.bar_chart(
            model_df.set_index("Model")
        )

        st.dataframe(
            model_df.assign(
                **{
                    "Validation Accuracy":
                    model_df["Validation Accuracy"].map(
                        lambda value: f"{value:.2f}%"
                    )
                }
            ),
            hide_index=True,
            use_container_width=True
        )

        st.markdown(
            """
            **Insight:** Baseline CNN menghasilkan validation accuracy tertinggi
            sebesar **93.33%**, diikuti Improvement CNN B sebesar **91.11%** dan
            Improvement CNN A sebesar **73.33%**.

            Walaupun Baseline CNN memiliki accuracy tertinggi secara keseluruhan,
            model final harus berasal dari tahap ANN Improvement. Oleh karena itu,
            **Improvement CNN B dipilih sebagai model terbaik** karena memiliki
            performa paling tinggi di antara model improvement dan hanya berbeda
            sekitar **2.22 percentage points** dari baseline.
            """
        )

    # =========================================================
    # 3. VALIDATION VS TEST
    # =========================================================

    elif visualization_option == "Validation vs Test Performance":
        st.markdown("#### Generalization of Improvement CNN B")

        generalization_df = pd.DataFrame(
            {
                "Dataset": [
                    "Validation",
                    "Test"
                ],
                "Accuracy": [
                    91.11,
                    92.22
                ]
            }
        )

        st.bar_chart(
            generalization_df.set_index("Dataset")
        )

        validation_accuracy = 91.11
        test_accuracy = 92.22
        gap = test_accuracy - validation_accuracy

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Validation Accuracy",
                f"{validation_accuracy:.2f}%"
            )

        with col2:
            st.metric(
                "Test Accuracy",
                f"{test_accuracy:.2f}%"
            )

        with col3:
            st.metric(
                "Difference",
                f"{gap:+.2f} pp"
            )

        st.markdown(
            """
            **Insight:** Improvement CNN B memperoleh validation accuracy
            **91.11%** dan test accuracy **92.22%**. Selisihnya hanya sekitar
            **1.11 percentage points**, dengan test accuracy sedikit lebih tinggi.

            Gap yang kecil menunjukkan bahwa performa model relatif konsisten
            ketika diuji pada data yang belum digunakan selama training maupun
            proses pemilihan model. Hal ini menjadi indikasi bahwa kemampuan
            generalisasi model cukup baik.
            """
        )

    # =========================================================
    # 4. TEST PREDICTION DISTRIBUTION
    # =========================================================

    else:
        st.markdown("#### Prediction Distribution pada Test Set")

        prediction_df = pd.DataFrame(
            {
                "Class": [
                    "Car",
                    "Plane",
                    "Train"
                ],
                "Predicted Images": [
                    61,
                    59,
                    60
                ]
            }
        )

        st.bar_chart(
            prediction_df.set_index("Class")
        )

        st.dataframe(
            prediction_df,
            hide_index=True,
            use_container_width=True
        )

        st.markdown(
            """
            **Insight:** Distribusi prediction pada test set cukup seimbang,
            yaitu **61 Car, 59 Plane, dan 60 Train**. Hasil ini menunjukkan bahwa
            model tidak mengalami *model collapse* atau kecenderungan untuk
            memprediksi seluruh gambar ke satu class saja.

            Dari evaluasi recall, **Plane memiliki recall tertinggi sebesar
            96.67%**, sedangkan **Train memiliki recall terendah sebesar 88.33%**.
            Artinya, model paling konsisten mengenali Plane, sedangkan Train masih
            menjadi class yang relatif lebih sulit dibanding class lainnya.
            """
        )

    st.divider()

    st.subheader("Key EDA Insights")

    st.markdown(
        """
        - Gambar asli memiliki ukuran dan rasio aspek yang bervariasi sehingga
          perlu distandarkan menjadi **160 × 160 × 3**.
        - Seluruh gambar dikonversi menjadi RGB dan dinormalisasi ke rentang 0–1.
        - Image augmentation digunakan pada seluruh arsitektur CNN untuk
          meningkatkan variasi data training.
        - Background dapat ikut dipelajari model, misalnya langit pada Plane atau
          rel pada Train.
        - Model hanya mengenali tiga class, sehingga gambar di luar Car, Plane,
          dan Train tetap akan dipaksa masuk ke salah satu class tersebut.
        """
    )
