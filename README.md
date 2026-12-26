# Deployment UAS – Prediksi Keinginan Pindah Kerja

## Fitur aplikasi
- Seluruh **24 fitur prediktor** tersedia sebagai pilihan dropdown.
- Fitur kategorikal memakai `st.selectbox` dengan opsi dari dataset UAS.
- Fitur numerik juga dipilih melalui dropdown dari 31 titik kuantil dataset; pengguna tidak perlu mengetik angka.
- Hasil prediksi kelas 0/1 dan probabilitas kedua kelas.
- Menampilkan metrik accuracy, precision, recall, F1-score, dan confusion matrix.
- Model disimpan sebagai pipeline sehingga preprocessing ikut tersimpan.

## Fitur yang digunakan
Sesuai notebook: semua kolom kecuali `id_peserta`, `tanggal_daftar`, dan target `ingin_pindah_kerja`.
Target tidak ditampilkan sebagai input karena merupakan nilai yang diprediksi.

## Menjalankan lokal (Windows)
Disarankan Python 3.12 untuk kompatibilitas yang stabil.

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`.

## Deployment Streamlit Community Cloud
1. Upload seluruh isi folder ini ke repository GitHub.
2. Buka https://share.streamlit.io/ lalu pilih repository.
3. Main file path: `app.py`.
4. Pilih Python 3.12 jika tersedia, lalu Deploy.
5. Pastikan file `best_model_pindah_kerja.joblib`, `feature_options.json`, `model_metrics.json`, `app.py`, dan `requirements.txt` ada di root repository.

## Training ulang (opsional)
Model hasil training dari CSV yang disertakan dalam proses pembuatan paket sudah tersedia.
Jika ingin membangun ulang model dari dataset:
```bash
python train_model.py --csv UAS_DS_BENGKOD.csv
```

## Metode model
Random Forest (`n_estimators=100`, `max_depth=None`, `min_samples_split=2`, `random_state=42`) dengan imputasi median untuk numerik, imputasi modus + One-Hot Encoding untuk kategorikal, StandardScaler untuk numerik, dan SMOTE pada data latih. Pembagian data 80:20 secara stratified dengan `random_state=42`.
