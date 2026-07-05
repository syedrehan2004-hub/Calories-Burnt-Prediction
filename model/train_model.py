"""
=============================================================
  Calories Burnt Prediction - Model Training Script
  B.E./B.Tech AI-ML Mini Project
=============================================================
  Author  : Student
  Dataset : dataset/calories.csv (15,000 samples)
  Model   : Random Forest Regressor
  Output  : ../model.pkl
=============================================================
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ── 0. Paths ────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "dataset", "calories.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

# ── 1. Load Dataset ─────────────────────────────────────────
print("\n📂  Loading dataset ...")
df = pd.read_csv(DATA_PATH)
print(f"    Shape   : {df.shape}")
print(f"    Columns : {list(df.columns)}")
print("\n📊  First 5 rows:")
print(df.head().to_string())

# ── 2. Basic EDA ─────────────────────────────────────────────
print("\n📈  Dataset statistics:")
print(df.describe().to_string())

print(f"\n🔍  Missing values: {df.isnull().sum().sum()}")

# ── 3. Encode Categorical Feature ───────────────────────────
print("\n🔄  Encoding 'Gender' column ...")
le = LabelEncoder()
df["Gender"] = le.fit_transform(df["Gender"])   # male→1 / female→0
print(f"    Classes : {list(le.classes_)}  →  {list(range(len(le.classes_)))}")

# ── 4. Feature / Target Split ────────────────────────────────
FEATURES = ["Gender", "Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp"]
TARGET   = "Calories"

X = df[FEATURES]
y = df[TARGET]

print(f"\n🎯  Features : {FEATURES}")
print(f"    Target  : {TARGET}")

# ── 5. Train / Test Split ────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print(f"\n✂️   Train size : {X_train.shape[0]}")
print(f"    Test  size : {X_test.shape[0]}")

# ── 6. Train Random Forest Regressor ─────────────────────────
print("\n🌲  Training Random Forest Regressor ...")
model = RandomForestRegressor(
    n_estimators   = 200,   # number of trees
    max_depth      = None,  # grow until pure leaves
    min_samples_split = 5,
    min_samples_leaf  = 2,
    random_state   = 42,
    n_jobs         = -1     # use all CPU cores
)
model.fit(X_train, y_train)
print("    Training complete ✓")

# ── 7. Evaluation ────────────────────────────────────────────
print("\n📉  Evaluating on test set ...")
y_pred = model.predict(X_test)

r2  = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print(f"\n╔══════════════════════════════════╗")
print(f"║       MODEL PERFORMANCE          ║")
print(f"╠══════════════════════════════════╣")
print(f"║  R² Score  : {r2:.4f}              ║")
print(f"║  MAE       : {mae:.2f} calories      ║")
print(f"║  MSE       : {mse:.2f}               ║")
print(f"║  RMSE      : {rmse:.2f} calories      ║")
print(f"╚══════════════════════════════════╝")

# ── 8. Feature Importance ────────────────────────────────────
print("\n🔑  Feature importances:")
importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
for feat, imp in importances.items():
    bar = "█" * int(imp * 50)
    print(f"    {feat:<13} {imp:.4f}  {bar}")

# ── 9. Sample Predictions ────────────────────────────────────
print("\n🔮  Sample predictions vs actual:")
sample = X_test.iloc[:5].copy()
sample_pred = model.predict(sample)
sample_actual = y_test.iloc[:5].values
for i, (pred, actual) in enumerate(zip(sample_pred, sample_actual)):
    diff = abs(pred - actual)
    print(f"    [{i+1}]  Predicted: {pred:.1f} kcal  |  Actual: {actual:.1f} kcal  |  Diff: {diff:.1f}")

# ── 10. Save Model with Metadata ─────────────────────────────
print(f"\n💾  Saving model to {MODEL_PATH} ...")
model_bundle = {
    "model"    : model,
    "features" : FEATURES,
    "encoder"  : le,
    "metrics"  : {"r2": r2, "mae": mae, "mse": mse, "rmse": rmse}
}
with open(MODEL_PATH, "wb") as f:
    pickle.dump(model_bundle, f)

size_kb = os.path.getsize(MODEL_PATH) / 1024
print(f"    Saved! ({size_kb:.1f} KB)")
print("\n✅  Done! Run `python app.py` to start the web app.\n")
