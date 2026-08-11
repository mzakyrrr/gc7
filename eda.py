"""Reusable EDA information for the Streamlit deployment."""

import streamlit as st

DATASET_DISTRIBUTION = {
    "Car": 400,
    "Plane": 400,
    "Train": 400
}

EDA_INSIGHTS = [
    "Distribusi class awal seimbang (400 gambar per class).",
    "Ukuran gambar asli bervariasi sehingga diperlukan resize ke 180x180.",
    "Car, plane, dan train memiliki karakteristik visual yang berbeda "
    "(roda/bentuk kompak, sayap, rel/struktur memanjang).",
    "Background dapat ikut dipelajari model dan menjadi sumber bias."
]


def render_eda():
    """Render the EDA summary section of the dashboard."""
    st.subheader("📊 EDA Summary")
    st.bar_chart(DATASET_DISTRIBUTION)
    st.write(
        "Dataset memiliki distribusi awal yang seimbang, yaitu 400 gambar "
        "untuk setiap class."
    )
    st.markdown("**Insight utama:**")
    for insight in EDA_INSIGHTS:
        st.markdown(f"- {insight}")
