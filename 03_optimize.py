"""
Kiosk Braket Tasarımı — Generative Design Optimizatör
======================================================
Verilen kiosk ekran ağırlığı için:
  -> En hafif / en ucuz / en güvenli braketi AI ile bul
  -> Pareto frontier analizi (ağırlık vs güvenlik tradeoff)
  -> İnteraktif sonuç tablosu

Kullanım:
  python 03_optimize.py --mass 15 --goal lightweight
  python 03_optimize.py --mass 25 --goal safe
  python 03_optimize.py --mass 15 --goal pareto
"""

import argparse
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from scipy.optimize import differential_evolution

# ----------------------------------------------
# ARGÜMANLAR
# ----------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--mass",    type=float, default=15.0,
                    help="Ekran ağırlığı [kg]")
parser.add_argument("--dyn",     type=float, default=1.5,
                    help="Dinamik katsayı (titreşim/çarpma, varsayılan 1.5)")
parser.add_argument("--goal",    choices=["lightweight", "safe", "cheap", "pareto"],
                    default="lightweight")
args = parser.parse_args()

# ----------------------------------------------
# MODELLERİ YÜKLE
# ----------------------------------------------
model_path = Path(__file__).parent / "models"

clf        = joblib.load(model_path / "clf_valid.pkl")
scaler_cls = joblib.load(model_path / "scaler_cls.pkl")
le         = joblib.load(model_path / "label_encoder.pkl")

reg_stress = joblib.load(model_path / "reg_sigma_vm_MPa.pkl")
scaler_s   = joblib.load(model_path / "scaler_sigma_vm_MPa.pkl")

reg_defl   = joblib.load(model_path / "reg_deflection_mm.pkl")
scaler_d   = joblib.load(model_path / "scaler_deflection_mm.pkl")

reg_sf     = joblib.load(model_path / "reg_safety_factor.pkl")
scaler_sf  = joblib.load(model_path / "scaler_safety_factor.pkl")

with open(model_path / "meta.json") as f:
    meta = json.load(f)

FEATURES  = meta["features"]
MATERIALS = meta["materials"]

# Malzeme özellikleri (maliyet ve yoğunluk hesabı için)
MAT_PROPS = {
    "S235_steel": {"rho": 7850, "cost": 1.0},
    "Al6061":     {"rho": 2700, "cost": 2.8},
    "S355_steel": {"rho": 7850, "cost": 1.4},
}

# ----------------------------------------------
# YARDIMCI FONKSİYONLAR
# ----------------------------------------------

def build_feature_vector(arm_len, arm_w, thick, flange_h,
                          has_gusset, gusset_t, mat_idx):
    return np.array([[
        mat_idx, arm_len, arm_w, thick,
        flange_h, has_gusset, gusset_t,
        args.mass, args.dyn
    ]])

def predict_all(x):
    """Tüm modelleri çalıştır, sözlük döndür."""
    X_cls = scaler_cls.transform(x)
    valid_prob = clf.predict_proba(X_cls)[0][1]

    stress = reg_stress.predict(scaler_s.transform(x))[0]
    defl   = reg_defl.predict(scaler_d.transform(x))[0]
    sf     = reg_sf.predict(scaler_sf.transform(x))[0]

    mat_name = le.inverse_transform([int(round(x[0][0]))])[0]
    props    = MAT_PROPS[mat_name]

    L  = x[0][1] / 1000
    W  = x[0][2] / 1000
    t  = x[0][3] / 1000
    fh = x[0][4] / 1000
    tg = x[0][6] / 1000
    hg = x[0][5]

    vol = L*W*t + fh*W*t + hg*0.5*L*fh*tg
    mass   = vol * props["rho"]
    cost   = mass * props["cost"]

    return {
        "valid_prob": valid_prob,
        "stress_MPa": stress,
        "defl_mm":    defl,
        "safety_factor": sf,
        "mass_g":     mass * 1000,
        "cost_idx":   cost,
    }

def make_objective(goal, mat_idx):
    """Hedef fonksiyonu oluştur."""
    def objective(params):
        arm_len, arm_w, thick, flange_h, gusset_t = params
        has_gusset = 1 if gusset_t > 1.0 else 0

        x = build_feature_vector(arm_len, arm_w, thick, flange_h,
                                  has_gusset, gusset_t, mat_idx)
        r = predict_all(x)

        # Geçersiz tasarımlara ağır ceza
        penalty = 0.0
        if r["valid_prob"] < 0.80:
            penalty += (0.80 - r["valid_prob"]) * 1e4

        if goal == "lightweight":
            return r["mass_g"] + penalty
        elif goal == "safe":
            return -r["safety_factor"] + penalty   # maximize
        elif goal == "cheap":
            return r["cost_idx"] + penalty

    return objective

# ----------------------------------------------
# OPTİMİZASYON
# ----------------------------------------------
BOUNDS = [
    (80,  300),   # arm_length_mm
    (40,  120),   # arm_width_mm
    (3,   12),    # thickness_mm
    (60,  200),   # flange_h_mm
    (0,   8),     # gusset_thick_mm (0 = gussetsiz)
]

print(f"\n{'='*55}")
print(f"  Kiosk Braket Generative Design Optimizasyonu")
print(f"{'='*55}")
print(f"  Ekran ağırlığı : {args.mass} kg")
print(f"  Dinamik katsayı: {args.dyn}")
print(f"  Hedef          : {args.goal}")
print(f"{'='*55}\n")

if args.goal == "pareto":
    # -- PARETO ANALİZİ: her malzeme için lightweight & safe optimize et --
    results = []
    for mat_name in MATERIALS:
        mat_idx = list(le.classes_).index(mat_name)
        for goal in ["lightweight", "safe"]:
            obj = make_objective(goal, mat_idx)
            res = differential_evolution(obj, BOUNDS, seed=42,
                                         maxiter=80, tol=1e-3,
                                         popsize=8, workers=1)
            arm_len, arm_w, thick, flange_h, gusset_t = res.x
            has_g = 1 if gusset_t > 1.0 else 0
            x = build_feature_vector(arm_len, arm_w, thick, flange_h,
                                      has_g, gusset_t, mat_idx)
            r = predict_all(x)
            results.append({
                "material":   mat_name,
                "goal":       goal,
                "arm_len":    round(arm_len, 1),
                "arm_w":      round(arm_w, 1),
                "thick":      round(thick, 2),
                "flange_h":   round(flange_h, 1),
                "has_gusset": has_g,
                "gusset_t":   round(gusset_t, 2),
                **{k: round(v, 3) for k, v in r.items()},
            })

    df_res = pd.DataFrame(results)
    print(df_res.to_string(index=False))
    df_res.to_csv(Path(__file__).parent / "data" / "pareto_results.csv", index=False)
    print(f"\nPareto sonuçları kaydedildi.")

else:
    # -- TEK HEDEF OPTİMİZASYON --
    all_results = []
    for mat_name in MATERIALS:
        mat_idx = list(le.classes_).index(mat_name)
        obj = make_objective(args.goal, mat_idx)
        res = differential_evolution(obj, BOUNDS, seed=42,
                                     maxiter=100, tol=1e-3,
                                     popsize=8, workers=1)
        arm_len, arm_w, thick, flange_h, gusset_t = res.x
        has_g = 1 if gusset_t > 1.0 else 0
        x = build_feature_vector(arm_len, arm_w, thick, flange_h,
                                  has_g, gusset_t, mat_idx)
        r = predict_all(x)
        all_results.append((mat_name, res.x, r))

    # En iyiyi seç
    if args.goal == "lightweight":
        best = min(all_results, key=lambda x: x[2]["mass_g"])
    elif args.goal == "safe":
        best = max(all_results, key=lambda x: x[2]["safety_factor"])
    elif args.goal == "cheap":
        best = min(all_results, key=lambda x: x[2]["cost_idx"])

    mat_name, params, r = best
    arm_len, arm_w, thick, flange_h, gusset_t = params
    has_g = 1 if gusset_t > 1.0 else 0

    print(f"  OPTİMAL TASARIM ({args.goal.upper()})")
    print(f"{'-'*40}")
    print(f"  Malzeme        : {mat_name}")
    print(f"  Kol uzunluğu   : {arm_len:.1f} mm")
    print(f"  Kol genişliği  : {arm_w:.1f} mm")
    print(f"  Et kalınlığı   : {thick:.2f} mm")
    print(f"  Flanş yüksekl. : {flange_h:.1f} mm")
    print(f"  Takviye nervürü: {'Evet' if has_g else 'Hayır'}"
          + (f" ({gusset_t:.1f} mm)" if has_g else ""))
    print(f"{'-'*40}")
    print(f"  Von Mises geril: {r['stress_MPa']:.1f} MPa")
    print(f"  Defleksiyon    : {r['defl_mm']:.3f} mm")
    print(f"  Güvenlik kat.  : {r['safety_factor']:.2f}")
    print(f"  Kütle          : {r['mass_g']:.1f} g")
    print(f"  Maliyet endeksi: {r['cost_idx']:.3f}")
    print(f"  Geçerlilik     : %{r['valid_prob']*100:.1f}")
    print(f"{'='*55}")

    # Tüm malzeme karşılaştırması
    print("\n  TÜM MALZEME KARŞILAŞTIRMASI")
    print(f"{'-'*55}")
    print(f"  {'Malzeme':<15} {'Stress':>8} {'Defl':>8} {'SF':>6} {'Kütle':>8} {'Maliyet':>8}")
    print(f"  {'':-<15} {'(MPa)':>8} {'(mm)':>8} {'':>6} {'(g)':>8} {'idx':>8}")
    for mat_name, _, r in sorted(all_results, key=lambda x: x[2]["mass_g"]):
        print(f"  {mat_name:<15} "
              f"{r['stress_MPa']:>8.1f} "
              f"{r['defl_mm']:>8.3f} "
              f"{r['safety_factor']:>6.2f} "
              f"{r['mass_g']:>8.1f} "
              f"{r['cost_idx']:>8.3f}")
    print(f"{'='*55}")
