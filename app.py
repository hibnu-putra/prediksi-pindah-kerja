import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CUSTOM CSS MODERN DARK UI ---
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top left, #1e293b 0%, #0f172a 45%, #090d16 100%);
        color: #f1f5f9;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* Hero Header */
    .hero-card {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.16) 0%, rgba(16, 185, 129, 0.08) 100%);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 18px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.5rem;
    }
    .hero-title {
        font-size: 1.95rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0 0 0.45rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #cbd5e1;
        margin: 0 0 1rem 0;
        line-height: 1.55;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(96, 165, 250, 0.35);
        color: #93c5fd;
    }
    .badge.green {
        border-color: rgba(52, 211, 153, 0.35);
        color: #6ee7b7;
    }

    /* Section Card Header */
    .section-header {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        margin-bottom: 0.25rem;
    }
    .section-num {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 26px;
        height: 26px;
        border-radius: 8px;
        background: linear-gradient(135deg, #3b82f6, #2563eb);
        color: #ffffff;
        font-size: 0.82rem;
        font-weight: 700;
    }
    .section-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
    }
    .section-desc {
        font-size: 0.83rem;
        color: #94a3b8;
        margin: 0 0 1rem 0;
    }

    /* Styling st.container(border=True) */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(15, 23, 42, 0.68);
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        border-radius: 16px !important;
        padding: 1.25rem 1.4rem 0.9rem 1.4rem !important;
        margin-bottom: 1rem;
    }

    /* Tombol Submit Utama */
    div.stFormSubmitButton > button {
        background: linear-gradient(90deg, #2563eb 0%, #3b82f6 50%, #0ea5e9 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.78rem 1.5rem !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        letter-spacing: 0.01em;
        box-shadow: 0 8px 24px rgba(37, 99, 235, 0.35);
        transition: all 0.2s ease;
    }
    div.stFormSubmitButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 12px 28px rgba(37, 99, 235, 0.5);
    }

    /* Label input */
    label[data-testid="stWidgetLabel"] p {
        font-size: 0.86rem !important;
        font-weight: 600 !important;
        color: #e2e8f0 !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #0b1120;
        border-right: 1px solid rgba(148, 163, 184, 0.12);
    }

    /* Kartu Hasil Prediksi */
    .result-card {
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
    }
    .result-high {
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid rgba(248, 113, 113, 0.4);
    }
    .result-low {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(52, 211, 153, 0.4);
    }
    .result-label {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 700;
        opacity: 0.9;
    }
    .result-title {
        font-size: 1.45rem;
        font-weight: 800;
        margin: 0.25rem 0 0.45rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- LOAD MODEL ---
MODEL_PATH = "best_model_pindah_kerja.joblib"

@st.cache_resource
def load_model(path):
    if not os.path.exists(path):
        return None
    return joblib.load(path)

model = load_model(MODEL_PATH)

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### ℹ️ Tentang Model")
    st.info(
        "**Pipeline Terbaik:** Random Forest\n\n"
        "**Jumlah Fitur:** 11 Fitur Utama\n\n"
        "**Target Prediksi:**\n"
        "- `1` → Cenderung **Ingin Pindah Kerja**\n"
        "- `0` → Cenderung **Bertahan**"
    )
    st.markdown("---")
    st.markdown("### 💡 Petunjuk Singkat")
    st.caption(
        "1. Atur parameter peserta pada 3 bagian form.\n"
        "2. Opsi **Tidak Diketahui** otomatis diubah ke `NaN` agar ditangani oleh *imputer* pipeline.\n"
        "3. Klik **Prediksi Sekarang** untuk melihat hasil."
    )
    st.markdown("---")
    status_text = "🟢 Model siap digunakan" if model is not None else "🔴 File model tidak ditemukan"
    st.caption(status_text)

# --- HERO HEADER ---
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">💼 Prediksi Keinginan Pindah Kerja Peserta Pelatihan</div>
        <div class="hero-subtitle">
            Aplikasi berbasis <b>Machine Learning</b> menggunakan pipeline terbaik
            (<code>Random Forest</code>, <b>11 fitur utama</b>) untuk memprediksi apakah seorang peserta pelatihan
            cenderung <b>ingin pindah kerja (<code>1</code>)</b> atau <b>bertahan (<code>0</code>)</b>.
        </div>
        <div class="badge-row">
            <span class="badge">🌲 Random Forest Pipeline</span>
            <span class="badge green">📊 11 Fitur Utama</span>
            <span class="badge">⚡ Prediksi Real-time</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if model is None:
    st.error(
        f"File model `{MODEL_PATH}` tidak ditemukan. "
        "Pastikan Anda sudah mengunduh file tersebut dari Google Colab dan "
        "meletakkannya di folder yang sama dengan `app.py`."
    )
    st.stop()

# --- FORM INPUT (11 FITUR UTAMA) ---
with st.form("form_prediksi"):

    # Bagian 1
    with st.container(border=True):
        st.markdown(
            """
            <div class="section-header">
                <span class="section-num">1</span>
                <span class="section-title">Faktor Kunci & Kondisi Pekerjaan</span>
            </div>
            <p class="section-desc">Indikator kepuasan kerja, indeks kota, serta kompensasi peserta saat ini.</p>
            """,
            unsafe_allow_html=True,
        )
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            skor_kepuasan_kerja = st.slider("Skor Kepuasan Kerja", 30.0, 90.0, 69.3, step=0.1)
        with c2:
            indeks_pembangunan_kota = st.slider("Indeks Pembangunan Kota", 0.40, 1.00, 0.90, step=0.01)
        with c3:
            persentase_kenaikan_gaji = st.slider("Persentase Kenaikan Gaji (%)", 0.0, 20.0, 11.4, step=0.1)
        with c4:
            estimasi_gaji_bulanan_juta = st.number_input("Estimasi Gaji Bulanan (Juta Rp)", 0.0, 50.0, 17.9, step=0.1)

    # Bagian 2
    with st.container(border=True):
        st.markdown(
            """
            <div class="section-header">
                <span class="section-num">2</span>
                <span class="section-title">Perilaku, Perusahaan & Jarak</span>
            </div>
            <p class="section-desc">Aktivitas pencarian kerja, karakteristik perusahaan, dan jarak tempuh harian.</p>
            """,
            unsafe_allow_html=True,
        )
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

    # Bagian 3
    with st.container(border=True):
        st.markdown(
            """
            <div class="section-header">
                <span class="section-num">3</span>
                <span class="section-title">Pengalaman & Data Pelatihan</span>
            </div>
            <p class="section-desc">Rekam jejak pengalaman kerja dan data performa selama pelatihan.</p>
            """,
            unsafe_allow_html=True,
        )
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
    prob_pindah = float(proba[1] * 100)
    prob_bertahan = float(proba[0] * 100)

    st.markdown("### 📊 Hasil Prediksi")

    res_col1, res_col2 = st.columns([1.35, 1])
    with res_col1:
        if pred == 1:
            st.markdown(
                f"""
                <div class="result-card result-high">
                    <div class="result-label" style="color:#fca5a5;">Prediksi Kelas: 1 • Risiko Tinggi</div>
                    <div class="result-title" style="color:#f87171;">⚠️ Cenderung Ingin Pindah Kerja</div>
                    <p style="color:#e2e8f0; margin:0; font-size:0.93rem;">
                        Model memperkirakan peserta ini memiliki peluang tinggi (<b>{prob_pindah:.1f}%</b>)
                        untuk mencari pekerjaan baru setelah pelatihan.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-card result-low">
                    <div class="result-label" style="color:#6ee7b7;">Prediksi Kelas: 0 • Risiko Rendah</div>
                    <div class="result-title" style="color:#34d399;">✅ Cenderung Bertahan</div>
                    <p style="color:#e2e8f0; margin:0; font-size:0.93rem;">
                        Model memperkirakan peserta ini cenderung bertahan di perusahaan saat ini
                        dengan probabilitas bertahan <b>{prob_bertahan:.1f}%</b>.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with res_col2:
        with st.container(border=True):
            st.metric("Probabilitas Ingin Pindah Kerja", f"{prob_pindah:.1f}%")
            st.progress(int(round(prob_pindah)))
            st.caption(f"Probabilitas Bertahan: {prob_bertahan:.1f}% | Ingin Pindah: {prob_pindah:.1f}%")

    with st.expander("Lihat Data Input yang Dikirim ke Pipeline"):
        st.dataframe(input_data, use_container_width=True)
