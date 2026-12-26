import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja",
    page_icon="💼",
    layout="wide"
)

# --- LOAD MODEL ---
MODEL_PATH = "best_model_pindah_kerja.joblib"

@st.cache_resource
def load_model(path):
    if not os.path.exists(path):
        return None
    return joblib.load(path)

model = load_model(MODEL_PATH)

# --- HEADER ---
st.title("💼 Prediksi Keinginan Pindah Kerja Peserta Pelatihan")
st.markdown(
    "Aplikasi berbasis **Machine Learning** menggunakan pipeline terbaik "
    "(`Random Forest`, **11 fitur utama**) untuk memprediksi apakah seorang peserta pelatihan "
    "cenderung **ingin pindah kerja (`1`)** atau **bertahan (`0`)**."
)

if model is None:
    st.error(
        f"File model `{MODEL_PATH}` tidak ditemukan. "
        "Pastikan Anda sudah mengunduh file tersebut dari Google Colab dan "
        "meletakkannya di folder yang sama dengan `app.py`."
    )
    st.stop()

st.divider()

# --- FORM INPUT (11 FITUR UTAMA) ---
with st.form("form_prediksi"):
    st.subheader("1. Faktor Kunci & Kondisi Pekerjaan")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        skor_kepuasan_kerja = st.slider("Skor Kepuasan Kerja", 30.0, 90.0, 69.3, step=0.1)
    with c2:
        indeks_pembangunan_kota = st.slider("Indeks Pembangunan Kota", 0.40, 1.00, 0.90, step=0.01)
    with c3:
        persentase_kenaikan_gaji = st.slider("Persentase Kenaikan Gaji (%)", 0.0, 20.0, 11.4, step=0.1)
    with c4:
        estimasi_gaji_bulanan_juta = st.number_input("Estimasi Gaji Bulanan (Juta Rp)", 0.0, 50.0, 17.9, step=0.1)

    st.subheader("2. Perilaku, Perusahaan & Jarak")
    c5, c6, c7, c8 = st.columns(4)
    with c5:
        akses_lamaran_linkedin = st.selectbox(
            "Akses Lamaran LinkedIn",
            ["Tidak Pernah", "Kadang", "Sering", "Tidak Diketahui"]
        )
    with c6:
        ukuran_perusahaan = st.selectbox(
            "Ukuran Perusahaan",
            ["Tidak Diketahui", "<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+"]
        )
    with c7:
        tipe_perusahaan = st.selectbox(
            "Tipe Perusahaan",
            ["Tidak Diketahui", "Swasta (PT)", "Startup berpendanaan", "Startup tahap awal", "Sektor publik", "LSM", "Lainnya"]
        )
    with c8:
        jarak_rumah_ke_kantor_km = st.slider("Jarak Rumah ke Kantor (km)", 1.0, 60.0, 30.0, step=1.0)

    st.subheader("3. Pengalaman & Data Pelatihan")
    c9, c10, c11 = st.columns(3)
    with c9:
        lama_pengalaman_thn = st.number_input("Lama Pengalaman Kerja (Tahun)", 0.0, 30.0, 9.0, step=0.5)
    with c10:
        skor_tes_awal = st.slider("Skor Tes Awal", 0.0, 100.0, 62.1, step=0.1)
    with c11:
        jam_pelatihan = st.number_input("Jam Pelatihan", 1.0, 350.0, 47.0, step=1.0)

    submitted = st.form_submit_button("🔍 Prediksi Sekarang", use_container_width=True)

# --- PREDIKSI ---
if submitted:
    input_data = pd.DataFrame([{
        "akses_lamaran_linkedin": akses_lamaran_linkedin,
        "skor_kepuasan_kerja": skor_kepuasan_kerja,
        "indeks_pembangunan_kota": indeks_pembangunan_kota,
        "persentase_kenaikan_gaji": persentase_kenaikan_gaji,
        "ukuran_perusahaan": ukuran_perusahaan,
        "tipe_perusahaan": tipe_perusahaan,
        "estimasi_gaji_bulanan_juta": estimasi_gaji_bulanan_juta,
        "lama_pengalaman_thn": lama_pengalaman_thn,
        "skor_tes_awal": skor_tes_awal,
        "jam_pelatihan": jam_pelatihan,
        "jarak_rumah_ke_kantor_km": jarak_rumah_ke_kantor_km,
    }])

    # Ubah 'Tidak Diketahui' ke np.nan agar ditangani oleh imputer pipeline
    input_data = input_data.replace("Tidak Diketahui", np.nan)

    pred = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0]
    prob_pindah = proba[1] * 100
    prob_bertahan = proba[0] * 100

    st.divider()
    st.subheader("Hasil Prediksi")

    res_col1, res_col2 = st.columns([1.2, 1])
    with res_col1:
        if pred == 1:
            st.error("### ⚠️ Cenderung **Ingin Pindah Kerja** (`1`)")
            st.write(
                "Model memperkirakan peserta ini memiliki peluang tinggi untuk "
                "mencari pekerjaan baru setelah pelatihan."
            )
        else:
            st.success("### ✅ Cenderung **Bertahan** (`0`)")
            st.write(
                "Model memperkirakan peserta ini cenderung bertahan di perusahaan saat ini."
            )

    with res_col2:
        st.metric("Probabilitas Ingin Pindah Kerja", f"{prob_pindah:.1f}%")
        st.progress(int(round(prob_pindah)))
        st.caption(f"Probabilitas Bertahan: {prob_bertahan:.1f}% | Ingin Pindah: {prob_pindah:.1f}%")

    with st.expander("Lihat Data Input yang Dikirim ke Pipeline"):
        st.dataframe(input_data)
