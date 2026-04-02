"""
Kiosk Braket Tasarımı — Surrogate Model Eğitimi
================================================
Sentetik veriyle iki model eğitir:
  1. Stress & deflection tahmincisi (regresyon)
  2. Tasarım geçerlilik sınıflandırıcısı

Surrogate model = FEA/simülasyon yerine geçen hızlı AI modeli.
Optimizasyon adımında FEA çalıştırmak yerine bu modeli kullanacağız.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.metrics import (mean_absolute_error, r2_score,
                             classification_report, confusion_matrix)

# ----------------------------------------------
# VERİ YÜKLE
# ----------------------------------------------
data_path = Path(__file__).parent / "data" / "bracket_synthetic.csv"
df = pd.read_csv(data_path)

print(f"Dataset: {len(df)} satır, {df['valid'].mean()*100:.1f}% geçerli")

# Kategorik -> sayısal
le = LabelEncoder()
df["material_enc"] = le.fit_transform(df["material"])

FEATURES = [
    "material_enc",
    "arm_length_mm",
    "arm_width_mm",
    "thickness_mm",
    "flange_h_mm",
    "has_gusset",
    "gusset_thick_mm",
    "screen_mass_kg",
    "dynamic_factor",
]

X = df[FEATURES].values

# ----------------------------------------------
# MODEL 1: STRESS TAHMİNCİSİ (Regresyon)
# ----------------------------------------------
print("\n-- Model 1: Stress & Deflection Tahmincisi --")

targets_reg = {
    "sigma_vm_MPa":  df["sigma_vm_MPa"].values,
    "deflection_mm": df["deflection_mm"].values,
    "safety_factor": df["safety_factor"].values,
}

models_reg = {}
scalers    = {}

for target_name, y in targets_reg.items():
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    model = GradientBoostingRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        random_state=42,
    )
    model.fit(X_tr_s, y_tr)
    y_pred = model.predict(X_te_s)

    mae = mean_absolute_error(y_te, y_pred)
    r2  = r2_score(y_te, y_pred)
    print(f"  {target_name:<18} MAE={mae:.4f}  R²={r2:.4f}")

    models_reg[target_name] = model
    scalers[target_name]    = scaler

# ----------------------------------------------
# MODEL 2: GEÇERLİLİK SINIFLANDIRICI
# ----------------------------------------------
print("\n-- Model 2: Tasarım Geçerlilik Sınıflandırıcı --")

y_cls = df["valid"].values
X_tr, X_te, y_tr, y_te = train_test_split(X, y_cls, test_size=0.2,
                                           random_state=42, stratify=y_cls)

scaler_cls = StandardScaler()
X_tr_s = scaler_cls.fit_transform(X_tr)
X_te_s = scaler_cls.transform(X_te)

clf = GradientBoostingClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    random_state=42,
)
clf.fit(X_tr_s, y_tr)
y_pred_cls = clf.predict(X_te_s)

print(classification_report(y_te, y_pred_cls, target_names=["Geçersiz", "Geçerli"]))

# Cross-validation
cv_scores = cross_val_score(clf, scaler_cls.transform(X), y_cls, cv=5, scoring="f1")
print(f"  Cross-val F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ----------------------------------------------
# ÖNEMLİ ÖZELLİKLER
# ----------------------------------------------
print("\n-- Özellik Önem Sıralaması (Geçerlilik Modeli) --")
importances = pd.Series(clf.feature_importances_, index=FEATURES)
for feat, imp in importances.sort_values(ascending=False).items():
    bar = "#" * int(imp * 50)
    print(f"  {feat:<22} {bar} {imp:.3f}")

# ----------------------------------------------
# KAYDET
# ----------------------------------------------
model_path = Path(__file__).parent / "models"
model_path.mkdir(exist_ok=True)

for name, m in models_reg.items():
    joblib.dump(m, model_path / f"reg_{name}.pkl")
    joblib.dump(scalers[name], model_path / f"scaler_{name}.pkl")

joblib.dump(clf,        model_path / "clf_valid.pkl")
joblib.dump(scaler_cls, model_path / "scaler_cls.pkl")
joblib.dump(le,         model_path / "label_encoder.pkl")

# Metadata kaydet (optimizasyon scriptine lazım)
import json
meta = {"features": FEATURES, "materials": list(le.classes_)}
with open(model_path / "meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print(f"\nModeller kaydedildi: {model_path}/")
print("Sonraki adım: python 03_optimize.py")
