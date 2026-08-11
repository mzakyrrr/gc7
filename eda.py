"""EDA content untuk web deployment Vehicle Image Classification."""

import streamlit as st


def show_eda():
    """Menampilkan ringkasan EDA yang konsisten dengan notebook modeling."""

    st.header("Exploratory Data Analysis")

    st.write(
        """
        Dataset yang digunakan merupakan dataset klasifikasi gambar kendaraan
        dengan tiga target class, yaitu **Car**, **Plane**, dan **Train**.
        Sebelum modeling, file gambar diperiksa untuk memastikan file dapat
        dibuka dan informasi seperti ukuran gambar, mode warna, dan rasio aspek
        dapat dianalisis.
        """
    )

    st.subheader("Target Classes")

    st.markdown(
        """
        - **Car**: kendaraan darat yang umumnya memiliki roda dan sering muncul
          dengan konteks jalan.
        - **Plane**: pesawat dengan fitur visual khas seperti sayap dan sering
          muncul bersama langit atau landasan.
        - **Train**: kendaraan rel yang cenderung memiliki bentuk memanjang dan
          sering muncul bersama rel atau stasiun.
        """
    )

    st.subheader("Image Size and Preprocessing")

    st.write(
        """
        Gambar asli pada dataset memiliki ukuran width, height, dan aspect ratio
        yang bervariasi. CNN membutuhkan input dengan dimensi yang konsisten,
        sehingga seluruh gambar di-resize menjadi **160 × 160 piksel** dan
        dikonversi menjadi **RGB 3 channel**.
        """
    )

    st.info(
        "Bentuk input akhir model: 160 × 160 × 3."
    )

    st.write(
        """
        Nilai pixel kemudian dinormalisasi dari rentang 0–255 menjadi 0–1.
        Standardisasi ukuran membuat seluruh gambar dapat diproses dalam batch
        yang sama sekaligus mengurangi kebutuhan komputasi dibanding menggunakan
        resolusi asli.
        """
    )

    st.subheader("Aspect Ratio")

    st.write(
        """
        Karena ukuran input model berbentuk persegi, gambar landscape atau
        portrait dapat mengalami sedikit perubahan proporsi ketika di-resize ke
        160 × 160. Untuk project klasifikasi ini, resize tetap digunakan karena
        objective model adalah mengenali kategori kendaraan, bukan melakukan
        pengukuran geometris objek.
        """
    )

    st.subheader("Image Augmentation")

    st.write(
        """
        Seluruh arsitektur CNN dilatih menggunakan image augmentation.
        Augmentation dibuat ringan melalui horizontal flip, rotasi kecil, dan
        zoom ringan agar model mendapatkan variasi visual tambahan tanpa
        menghasilkan transformasi kendaraan yang tidak realistis.
        """
    )

    st.subheader("Train, Validation, and Test")

    st.write(
        """
        Dataset dibagi secara stratified menjadi **70% train, 15% validation,
        dan 15% test** agar proporsi Car, Plane, dan Train tetap konsisten pada
        setiap subset. Test set hanya digunakan pada evaluasi akhir setelah
        model terbaik ditentukan.
        """
    )

    st.subheader("Key EDA Insights")

    st.markdown(
        """
        1. Ketiga class memiliki ciri visual yang berbeda sehingga cocok untuk
           tugas multiclass image classification.
        2. Resolusi gambar asli tidak seragam sehingga resize diperlukan.
        3. Background berpotensi ikut dipelajari model. Contohnya, langit dapat
           diasosiasikan dengan Plane dan rel dengan Train.
        4. Image augmentation membantu mengurangi ketergantungan model terhadap
           posisi dan framing tertentu.
        5. Model hanya dilatih untuk tiga class. Gambar di luar ketiga class
           tersebut tetap akan dipaksa masuk ke salah satu class yang tersedia.
        """
    )
