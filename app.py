import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "best_model_pindah_kerja.joblib"
OPTIONS_PATH = BASE_DIR / "feature_options.json"
METRICS_PATH = BASE_DIR / "model_metrics.json"

st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja",
    page_icon="💼",
    layout="wide",
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

st.title("💼 Prediksi Keinginan Pindah Kerja")
st.write(

)
st.info(
    "Semua fitur diisi dengan memilih opsi dari daftar. Tidak ada kolom yang "
    "mengharuskan pengguna mengetik nilai secara manual. Pilihan kategori berasal "
    "dari dataset UAS; pilihan numerik diambil dari titik kuantil dataset."
)

try:
    model = load_model()
    metadata = load_json(OPTIONS_PATH)
    metrics = load_json(METRICS_PATH)
except Exception as e:
    st.error(f"File pendukung aplikasi tidak dapat dimuat: {e}")
    st.stop()

st.subheader("1. Input data peserta")
st.caption(
    "Terdapat 24 fitur prediktor sesuai notebook. Kolom id_peserta dan tanggal_daftar "
    "tidak digunakan sebagai prediktor, sedangkan ingin_pindah_kerja merupakan target."
)

feature_names = metadata["features"]
input_values = {}

# Dua kolom agar formulir ringkas, tetapi semua fitur tetap ditampilkan.
left, right = st.columns(2)
for idx, feature in enumerate(feature_names):
    container = left if idx % 2 == 0 else right
    with container:
        if feature in metadata["categorical"]:
            choices = metadata["categorical"][feature]
            if not choices:
                choices = ["Tidak diketahui"]
            default_idx = 0
            # Pilihan default yang wajar bila nilai umum tersedia.
            preferred = {
                "jenis_kelamin": "Laki-laki",
                "pengalaman_relevan": "Ada",
                "status_kuliah": "Tidak kuliah",
                "pendidikan": "S1",
                "jurusan": "STEM",
                "sudah_ajukan_resign": "Belum",
                "kegiatan_ekstrakurikuler": "Tidak Ada",
                "akses_lamaran_linkedin": "Tidak Pernah",
            }.get(feature)
            if preferred in choices:
                default_idx = choices.index(preferred)
            selected = st.selectbox(
                feature.replace("_", " ").title(),
                options=choices,
                index=default_idx,
                key=f"input_{feature}",
                help=f"Pilihan diambil dari nilai kategori pada dataset untuk kolom {feature}.",
            )
            input_values[feature] = selected
        else:
            choices = metadata["numeric_options"].get(feature, [])
            if not choices:
                selected = st.selectbox(feature.replace("_", " ").title(), [0.0])
            else:
                # Nilai terdekat ke median dijadikan default.
                median_value = float(pd.Series(choices).median())
                default_idx = min(range(len(choices)), key=lambda i: abs(choices[i] - median_value))
                selected = st.selectbox(
                    feature.replace("_", " ").title(),
                    options=choices,
                    index=default_idx,
                    format_func=lambda x: f"{x:g}",
                    key=f"input_{feature}",
                    help=f"Pilihan angka diskret dari kuantil dataset untuk kolom {feature}.",
                )
            input_values[feature] = selected

st.divider()
if st.button("🔍 Prediksi Keinginan Pindah Kerja", type="primary", use_container_width=True):
    input_df = pd.DataFrame([input_values], columns=feature_names)
    try:
        prediction = int(model.predict(input_df)[0])
        probabilities = model.predict_proba(input_df)[0]
        classes = list(model.classes_)
        positive_index = classes.index(1)
        probability_yes = float(probabilities[positive_index])
        probability_no = 1.0 - probability_yes

        st.subheader("2. Hasil prediksi")
        m1, m2 = st.columns(2)
        m1.metric("Probabilitas ingin pindah kerja", f"{probability_yes * 100:.2f}%")
        m2.metric("Probabilitas tidak ingin pindah kerja", f"{probability_no * 100:.2f}%")
        st.progress(probability_yes)

        if prediction == 1:
            st.error(
                "**Prediksi: INGIN PINDAH KERJA (kelas 1).** "
                "Berdasarkan pola yang dipelajari model, peserta terindikasi ingin mencari pekerjaan baru."
            )
        else:
            st.success(
                "**Prediksi: TIDAK INGIN PINDAH KERJA (kelas 0).** "
                "Berdasarkan pola yang dipelajari model, peserta tidak terindikasi ingin mencari pekerjaan baru."
            )
        st.caption(
            "Hasil merupakan estimasi model machine learning, bukan kepastian keputusan individu."
        )
        with st.expander("Lihat ringkasan data yang dikirim ke model"):
            st.dataframe(input_df.T.rename(columns={0: "Nilai terpilih"}), use_container_width=True)
    except Exception as e:
        st.exception(e)

st.divider()
st.subheader("3. Informasi model dan evaluasi")
st.write("Model deployment: **Random Forest + preprocessing + SMOTE**.")
st.write("Pipeline menyimpan imputasi, scaling, one-hot encoding, SMOTE saat training, dan Random Forest.")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
c2.metric("Precision", f"{metrics['precision'] * 100:.2f}%")
c3.metric("Recall", f"{metrics['recall'] * 100:.2f}%")
c4.metric("F1-score", f"{metrics['f1_score'] * 100:.2f}%")

with st.expander("Confusion matrix pada data uji"):
    cm = metrics["confusion_matrix"]
    st.write("Baris = kelas aktual; kolom = kelas prediksi.")
    st.dataframe(
        pd.DataFrame(cm, index=["Aktual 0", "Aktual 1"], columns=["Prediksi 0", "Prediksi 1"]),
        use_container_width=True
    )

st.caption(
    "Eksperimen evaluasi menggunakan train-test split 80:20, stratified, random_state=42. "
    "Preprocessing dan SMOTE dipelajari pada data latih melalui pipeline."
)
