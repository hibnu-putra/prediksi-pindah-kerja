# Prediksi Keinginan Pindah Kerja Peserta Pelatihan

Aplikasi web berbasis **Streamlit** dan **Machine Learning** untuk memprediksi apakah seorang peserta pelatihan cenderung **ingin pindah kerja (`1`)** atau **bertahan (`0`)** berdasarkan 11 fitur utama.

## Model & Pipeline
- **Algoritma terbaik:** Random Forest
- **File model:** `best_model_pindah_kerja.joblib`
- **Jumlah fitur input:** 11 fitur utama (faktor kepuasan & kompensasi, perilaku & profil perusahaan, serta pengalaman & data pelatihan)
- **Penanganan missing value:** Opsi `Tidak Diketahui` dikonversi menjadi `NaN` agar ditangani oleh *imputer* di dalam pipeline

## Struktur Repositori
```text
├── .streamlit/
│   └── config.toml                # Konfigurasi tema gelap & warna aksen
├── app.py                         # Antarmuka aplikasi Streamlit
├── best_model_pindah_kerja.joblib # Pipeline model Random Forest terlatih
├── requirements.txt               # Daftar dependensi Python
└── README.md                      # Dokumentasi proyek
