import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).parent
df = pd.read_csv(BASE_DIR / "AirfoilSelfNoise.csv")

features = ["f", "alpha", "c", "U_infinity", "delta"]
target = "SSPL"
X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("regressor", RandomForestRegressor(
        n_estimators=300, random_state=42, n_jobs=-1
    )),
])
pipeline.fit(X_train, y_train)
prediction = pipeline.predict(X_test)

metrics = {
    "MAE": float(mean_absolute_error(y_test, prediction)),
    "RMSE": float(mean_squared_error(y_test, prediction) ** 0.5),
    "R2": float(r2_score(y_test, prediction)),
}
joblib.dump(pipeline, BASE_DIR / "model_airfoil.joblib")
with open(BASE_DIR / "metrics.json", "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

print("Model berhasil dilatih dan disimpan.")
print("Metrik evaluasi:", metrics)
print("Versi scikit-learn:", sklearn.__version__)
