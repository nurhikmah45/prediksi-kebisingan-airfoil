import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model_airfoil.joblib"
METRICS_PATH = BASE_DIR / "metrics.json"

st.set_page_config(page_title="Prediksi Kebisingan Airfoil", page_icon="✈️", layout="centered")
st.title("Prediksi Kebisingan Airfoil")
st.write(
    "Aplikasi ini memperkirakan tingkat kebisingan airfoil (SSPL) "
    "berdasarkan lima parameter masukan."
)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {MODEL_PATH.name}")
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except FileNotFoundError as err:
    st.error(f"Model belum tersedia. {err}")
    st.stop()
except Exception as err:
    st.error(f"Gagal memuat model: {err}")
    st.stop()

st.subheader("Masukkan parameter airfoil")
with st.form("prediction_form"):
    f = st.number_input("Frekuensi (f)", min_value=200.0, max_value=20000.0, value=1000.0, step=100.0)
    alpha = st.number_input("Sudut serang (alpha)", min_value=-20.0, max_value=30.0, value=0.0, step=0.5)
    c = st.number_input("Panjang chord (c)", min_value=0.01, max_value=1.0, value=0.3048, format="%.4f")
    u = st.number_input("Kecepatan aliran bebas (U_infinity)", min_value=10.0, max_value=100.0, value=71.3, step=1.0)
    delta = st.number_input("Ketebalan perpindahan sisi hisap (delta)", min_value=0.00001, max_value=0.1, value=0.002663, format="%.6f")
    submitted = st.form_submit_button("Prediksi SSPL", type="primary")

if submitted:
    values = [f, alpha, c, u, delta]
    if not all(np.isfinite(values)):
        st.error("Semua input harus berupa angka yang valid.")
    elif f <= 0 or c <= 0 or u <= 0 or delta <= 0:
        st.error("Frekuensi, chord, kecepatan, dan delta harus lebih besar dari 0.")
    else:
        try:
            input_df = pd.DataFrame([{
                "f": f, "alpha": alpha, "c": c,
                "U_infinity": u, "delta": delta
            }])
            result = float(model.predict(input_df)[0])
            if not np.isfinite(result):
                raise ValueError("Model menghasilkan nilai prediksi yang tidak valid.")
            st.success(f"Prediksi tingkat kebisingan (SSPL): {result:.3f} dB")
        except Exception as err:
            st.error(f"Prediksi gagal dilakukan: {err}")

st.divider()
st.subheader("Informasi model")
st.write("**Algoritma:** Random Forest Regressor (300 pohon)")
st.write("**Dataset:** AirfoilSelfNoise.csv (1.503 baris)")
st.write("**Fitur input:** f, alpha, c, U_infinity, delta")
st.write("**Target prediksi:** SSPL")

try:
    with open(METRICS_PATH, encoding="utf-8") as file:
        m = json.load(file)
    col1, col2, col3 = st.columns(3)
    col1.metric("MAE", f"{m['MAE']:.3f}")
    col2.metric("RMSE", f"{m['RMSE']:.3f}")
    col3.metric("R²", f"{m['R2']:.3f}")
except Exception:
    st.warning("Informasi metrik evaluasi belum dapat dibaca.")
