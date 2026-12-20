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
    "(`Random Forest`) untuk memprediksi apakah seorang peserta pelatihan "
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

# --- FORM INPUT ---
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

    st.subheader("2. Perilaku & Pengalaman Kerja")
    c5, c6, c7, c8 = st.columns(4)
    with c5:
        akses_lamaran_linkedin = st.selectbox(
            "Akses Lamaran LinkedIn",
            ["Tidak Pernah", "Kadang", "Sering", "Tidak Diketahui"]
        )
    with c6:
        lama_pengalaman_thn = st.number_input("Lama Pengalaman Kerja (Tahun)", 0.0, 30.0, 9.0, step=0.5)
    with c7:
        jeda_pindah_kerja_thn = st.selectbox(
            "Jeda Pindah Kerja Terakhir (Tahun)",
            ["Belum pernah", "1", "2", "3", "4", ">4", "Tidak Diketahui"]
        )
    with c8:
        pengalaman_relevan = st.selectbox(
            "Pengalaman Relevan dengan Pelatihan",
            ["Ada", "Tidak ada", "Tidak Diketahui"]
        )

    st.subheader("3. Profil Perusahaan & Departemen")
    c9, c10, c11, c12 = st.columns(4)
    with c9:
        ukuran_perusahaan = st.selectbox(
            "Ukuran Perusahaan",
            ["Tidak Diketahui", "<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+"]
        )
    with c10:
        tipe_perusahaan = st.selectbox(
            "Tipe Perusahaan",
            ["Tidak Diketahui", "Swasta (PT)", "Startup berpendanaan", "Startup tahap awal", "Sektor publik", "LSM", "Lainnya"]
        )
    with c11:
        departemen = st.selectbox(
            "Departemen Asal",
            ["IT", "FIN", "HR", "MKT", "OPS", "Tidak Diketahui"]
        )
    with c12:
        jarak_rumah_ke_kantor_km = st.slider("Jarak Rumah ke Kantor (km)", 1.0, 60.0, 30.0, step=1.0)

    st.subheader("4. Data Pelatihan & Demografi")
    c13, c14, c15, c16 = st.columns(4)
    with c13:
        jam_pelatihan = st.number_input("Jam Pelatihan", 1.0, 350.0, 47.0, step=1.0)
    with c14:
        skor_tes_awal = st.slider("Skor Tes Awal", 0.0, 100.0, 62.1, step=0.1)
    with c15:
        jenis_kelamin = st.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan", "Lainnya", "Tidak Diketahui"])
    with c16:
        status_kuliah = st.selectbox("Status Kuliah", ["Tidak kuliah", "Kuliah paruh waktu", "Kuliah penuh waktu", "Tidak Diketahui"])

    c17, c18, c19, c20, c21 = st.columns(5)
    with c17:
        pendidikan = st.selectbox("Pendidikan Terakhir", ["S1", "S2", "S3", "SMA", "SD", "Tidak Diketahui"])
    with c18:
        jurusan = st.selectbox("Jurusan", ["STEM", "Bisnis", "Humaniora", "Seni", "Lainnya", "Tanpa jurusan", "Tidak Diketahui"])
    with c19:
        sumber_info = st.selectbox("Sumber Info", ["LinkedIn", "Instagram", "Teman", "Website kampus", "Iklan", "Tidak Diketahui"])
    with c20:
        kegiatan_ekstrakurikuler = st.selectbox("Ekstrakurikuler", ["Tidak Ada", "Olahraga", "Relawan", "Seni", "Tidak Diketahui"])
    with c21:
        sertifikasi_it = st.selectbox(
            "Sertifikasi IT",
            [
                "Tidak Ada", "Analytics Translator", "Applied Statistics Pr",
                "AutoML Practitioner", "BI Dashboard Master", "Big Data Architect Li",
                "Certified Data Wrangl", "Cloud ETL Associate", "Computer Vision Start",
                "Data Ethics Officer", "Data Governance Basic", "Data Science Bootcamp",
                "Deep Learning Practit", "Experiment Design Pro", "Feature Store Admin",
                "Graph Analytics Cert", "ML Ops Foundations", "NLP Engineer Basic",
                "Python Automation Cer", "SQL Performance Speci", "Streaming Data Engine",
                "Time Series Specialis", "Tidak Diketahui"
            ]
        )

    submitted = st.form_submit_button("🔍 Prediksi Sekarang", use_container_width=True)

# --- PREDIKSI ---
if submitted:
    input_data = pd.DataFrame([{
        "indeks_pembangunan_kota": indeks_pembangunan_kota,
        "jenis_kelamin": jenis_kelamin,
        "pengalaman_relevan": pengalaman_relevan,
        "status_kuliah": status_kuliah,
        "pendidikan": pendidikan,
        "jurusan": jurusan,
        "lama_pengalaman_thn": lama_pengalaman_thn,
        "ukuran_perusahaan": ukuran_perusahaan,
        "tipe_perusahaan": tipe_perusahaan,
        "jeda_pindah_kerja_thn": jeda_pindah_kerja_thn,
        "jam_pelatihan": jam_pelatihan,
        "skor_tes_awal": skor_tes_awal,
        "skor_kepuasan_kerja": skor_kepuasan_kerja,
        "persentase_kenaikan_gaji": persentase_kenaikan_gaji,
        "sumber_info": sumber_info,
        "kegiatan_ekstrakurikuler": kegiatan_ekstrakurikuler,
        "akses_lamaran_linkedin": akses_lamaran_linkedin,
        "sertifikasi_it": sertifikasi_it,
        "jarak_rumah_ke_kantor_km": jarak_rumah_ke_kantor_km,
        "estimasi_gaji_bulanan_juta": estimasi_gaji_bulanan_juta,
        "departemen": departemen,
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
            st.error(f"### ⚠️ Cenderung **Ingin Pindah Kerja** (`1`)")
            st.write(
                "Model memperkirakan peserta ini memiliki peluang tinggi untuk "
                "mencari pekerjaan baru setelah pelatihan."
            )
        else:
            st.success(f"### ✅ Cenderung **Bertahan** (`0`)")
            st.write(
                "Model memperkirakan peserta ini cenderung bertahan di perusahaan saat ini."
            )

    with res_col2:
        st.metric("Probabilitas Ingin Pindah Kerja", f"{prob_pindah:.1f}%")
        st.progress(int(round(prob_pindah)))
        st.caption(f"Probabilitas Bertahan: {prob_bertahan:.1f}% | Ingin Pindah: {prob_pindah:.1f}%")

    with st.expander("Lihat Data Input yang Dikirim ke Pipeline"):
        st.dataframe(input_data)
