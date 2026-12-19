# Prediksi Kebisingan Airfoil

Aplikasi Streamlit untuk memprediksi nilai Sound Pressure Level (SSPL) dari parameter airfoil menggunakan dataset AirfoilSelfNoise.

## Dataset dan fitur
Dataset berisi 1.503 baris dan enam kolom. Lima fitur masukan adalah `f`, `alpha`, `c`, `U_infinity`, dan `delta`. Target yang diprediksi adalah `SSPL`.

## Model
- Algoritma: Random Forest Regressor, 300 trees
- Pembagian data: 80% data latih dan 20% data uji
- `random_state=42`
- Preprocessing dan model disimpan bersama dalam satu Pipeline Joblib (imputasi median, StandardScaler, Random Forest).

## Hasil evaluasi
- MAE: 1.301
- RMSE: 1.808
- R²: 0.935

## Versi library
- Python: 3.13.5 (lingkungan pembuatan model)
- pandas: 2.2.3
- NumPy: 2.3.5
- scikit-learn: 1.8.0
- joblib: 1.5.3
- Streamlit: dipasang melalui rentang versi `>=1.40,<2.0` pada requirements.

## Cara menjalankan secara lokal
1. Buat dan aktifkan virtual environment.
2. Instal dependensi: `pip install -r requirements.txt`
3. Jalankan aplikasi: `streamlit run app.py`

## Deployment
Unggah seluruh isi folder ini ke repository GitHub publik. Pada Streamlit Community Cloud, pilih repository, branch, dan `app.py` sebagai Main file path.
