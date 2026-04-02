"""
Kiosk Braket - Batch CAD Uretici (Hizli)
=========================================
Modelleri bir kez yukler, tum optimizasyonlari bellekte kostu uretir.
Sonra her tasarim icin CAD (STEP+STL+PNG) uretir.

Kullanim:
  py 05_batch_export.py                     # varsayilan
  py 05_batch_export.py --config batch.json # ozel konfigurasyon
  py 05_batch_export.py --dry_run           # sadece plan
  py 05_batch_export.py --no_cad            # sadece optimize, CAD uretme
"""

import argparse
import json
import sys
import time
import shutil
import subprocess
from pathlib import Path
from itertools import product

import numpy as np
import joblib
from scipy.optimize import differential_evolution

HERE = Path(__file__).parent

# ══════════════════════════════════════════════
# ARGUMAN PARSER
# ══════════════════════════════════════════════
parser = argparse.ArgumentParser()
parser.add_argument("--config",  type=str, default=None)
parser.add_argument("--dry_run", action="store_true")
parser.add_argument("--no_cad",  action="store_true", help="Sadece optimize, CAD uretme")
args = parser.parse_args()

# ══════════════════════════════════════════════
# KONFIGURASYON
# ══════════════════════════════════════════════
cfg_file = Path(args.config) if args.config else HERE / "batch.json"
if cfg_file.exists():
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    print(f"Konfigurasyon: {cfg_file}")
else:
    cfg = {
        "screen_masses":   [8, 15, 25],
        "dynamic_factors": [1.3, 1.5, 1.8],
        "goals":           ["lightweight", "safe", "cheap"],
        "profiles":        ["flat", "u_prof", "rhs", "l_prof"],
        "vesa_map":        {"8": "75x75", "15": "100x100", "25": "200x200"},
        "profile_h_map":   {"flat": 0, "u_prof": 60, "rhs": 60, "l_prof": 70},
        "thick_map":       {"flat": 6, "u_prof": 4, "rhs": 4, "l_prof": 5},
    }
    cfg_file.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Varsayilan konfigurasyon: {cfg_file}")

# ══════════════════════════════════════════════
# GOREV LISTESI
# ══════════════════════════════════════════════
masses   = cfg["screen_masses"]
dyns     = cfg["dynamic_factors"]
goals    = cfg["goals"]
profiles = cfg["profiles"]
vesa_map = {int(k): v for k, v in cfg["vesa_map"].items()}

tasks = []
for (mass, dyn), (goal, profile) in product(zip(masses, dyns), product(goals, profiles)):
    vesa     = vesa_map.get(int(mass), "100x100")
    thick    = cfg["thick_map"].get(profile, 5)
    profile_h = cfg["profile_h_map"].get(profile, 60)
    if profile == "flat":
        profile_h = thick
    tasks.append({
        "name":      f"m{int(mass)}kg_{goal[:3]}_{profile}",
        "mass":      mass,
        "dyn":       dyn,
        "goal":      goal,
        "profile":   profile,
        "vesa":      vesa,
        "thick":     thick,
        "profile_h": profile_h,
    })

total = len(tasks)

print(f"\n{'='*55}")
print(f"  BATCH URETIM PLANI")
print(f"{'='*55}")
print(f"  Toplam gorev   : {total}")
print(f"  Ekran agirligi : {masses} kg")
print(f"  Hedefler       : {goals}")
print(f"  Profiller      : {profiles}")
print(f"{'='*55}")

if args.dry_run:
    print(f"\n  {'#':<4} {'Ad':<30} {'kg':>4} {'Hedef':>10} {'Profil':>8} {'VESA':>8}")
    print(f"  {'-'*4} {'-'*30} {'-'*4} {'-'*10} {'-'*8} {'-'*8}")
    for j, t in enumerate(tasks, 1):
        print(f"  {j:<4} {t['name']:<30} {t['mass']:>4} {t['goal']:>10} {t['profile']:>8} {t['vesa']:>8}")
    print("\nDry run tamamlandi.")
    sys.exit(0)

# ══════════════════════════════════════════════
# MODELLERI BIR KEZ YUKLE
# ══════════════════════════════════════════════
print("\nSurrogate modeller yukleniyor...")
t0 = time.time()

model_path = HERE / "models"
clf        = joblib.load(model_path / "clf_valid.pkl")
scaler_cls = joblib.load(model_path / "scaler_cls.pkl")
le         = joblib.load(model_path / "label_encoder.pkl")
reg_stress = joblib.load(model_path / "reg_sigma_vm_MPa.pkl")
scaler_s   = joblib.load(model_path / "scaler_sigma_vm_MPa.pkl")
reg_defl   = joblib.load(model_path / "reg_deflection_mm.pkl")
scaler_d   = joblib.load(model_path / "scaler_deflection_mm.pkl")
reg_sf     = joblib.load(model_path / "reg_safety_factor.pkl")
scaler_sf  = joblib.load(model_path / "scaler_safety_factor.pkl")

MATERIALS = list(le.classes_)
MAT_PROPS = {
    "S235_steel": {"rho": 7850, "cost": 1.0},
    "Al6061":     {"rho": 2700, "cost": 2.8},
    "S355_steel": {"rho": 7850, "cost": 1.4},
}

print(f"Modeller yuklendi ({time.time()-t0:.1f}s) | Malzemeler: {MATERIALS}")

# ══════════════════════════════════════════════
# OPTIMIZASYON FONKSİYONLARI (bellekte)
# ══════════════════════════════════════════════
BOUNDS = [
    (80,  300),   # arm_length_mm
    (40,  120),   # arm_width_mm
    (3,   12),    # thickness_mm
    (60,  200),   # flange_h_mm
    (0,   8),     # gusset_thick_mm
]

def predict_metrics(arm_len, arm_w, thick, flange_h, gusset_t, mat_idx, mass, dyn):
    has_g = 1 if gusset_t > 1.0 else 0
    X = np.array([[mat_idx, arm_len, arm_w, thick, flange_h, has_g, gusset_t, mass, dyn]])

    valid_prob = clf.predict_proba(scaler_cls.transform(X))[0][1]
    stress     = reg_stress.predict(scaler_s.transform(X))[0]
    defl       = reg_defl.predict(scaler_d.transform(X))[0]
    sf         = reg_sf.predict(scaler_sf.transform(X))[0]

    mat_name = le.inverse_transform([int(round(mat_idx))])[0]
    props    = MAT_PROPS[mat_name]
    L_m  = arm_len / 1000
    W_m  = arm_w   / 1000
    t_m  = thick   / 1000
    fh_m = flange_h / 1000
    tg_m = gusset_t / 1000
    vol  = L_m*W_m*t_m + fh_m*W_m*t_m + has_g*0.5*L_m*fh_m*tg_m
    mass_g = vol * props["rho"] * 1000
    cost   = vol * props["rho"] * props["cost"]

    return valid_prob, stress, defl, sf, mass_g, cost

def run_optimize(goal, mass, dyn):
    """Tum malzemeler icin optimize et, en iyiyi dondur."""
    best_result = None
    best_score  = float("inf")

    for mat_name in MATERIALS:
        mat_idx = MATERIALS.index(mat_name)

        def objective(params):
            arm_len, arm_w, thick, flange_h, gusset_t = params
            vp, _, _, sf, mass_g, cost = predict_metrics(
                arm_len, arm_w, thick, flange_h, gusset_t, mat_idx, mass, dyn)
            penalty = max(0, 0.80 - vp) * 1e4
            if   goal == "lightweight": score = mass_g + penalty
            elif goal == "safe":        score = -sf    + penalty
            else:                       score = cost   + penalty
            return score

        res = differential_evolution(
            objective, BOUNDS,
            seed=42, maxiter=60, tol=1e-3, popsize=6,
            workers=1, mutation=(0.5, 1.0), recombination=0.7
        )

        arm_len, arm_w, thick, flange_h, gusset_t = res.x
        vp, stress, defl, sf, mass_g, cost = predict_metrics(
            arm_len, arm_w, thick, flange_h, gusset_t, mat_idx, mass, dyn)

        score = res.fun
        if score < best_score:
            best_score = score
            best_result = {
                "material":  mat_name,
                "arm_len":   round(arm_len, 1),
                "arm_w":     round(arm_w,  1),
                "thick":     round(thick,  2),
                "flange_h":  round(flange_h, 1),
                "gusset_t":  round(gusset_t, 2),
                "has_gusset": 1 if gusset_t > 1.0 else 0,
                "valid_prob": round(vp,    3),
                "sigma_MPa":  round(stress,2),
                "defl_mm":    round(defl,  4),
                "sf":         round(sf,    3),
                "mass_g":     round(mass_g,1),
                "cost_idx":   round(cost,  4),
            }

    return best_result

# ══════════════════════════════════════════════
# BATCH DONGU
# ══════════════════════════════════════════════
out_dir = HERE / "batch_output"
out_dir.mkdir(exist_ok=True)

results_log = []
t_batch = time.time()

print(f"\nBatch uretim basliyor... Cikti: {out_dir}/\n")
print(f"{'No':<5} {'Ad':<30} {'Mat':>12} {'Sigma':>7} {'Defl':>7} {'SF':>6} {'g':>7} {'Sure':>6}")
print(f"{'-'*5} {'-'*30} {'-'*12} {'-'*7} {'-'*7} {'-'*6} {'-'*7} {'-'*6}")

for j, task in enumerate(tasks, 1):
    t_task = time.time()

    # -- 1. Optimize ----------------------------------------
    opt = run_optimize(task["goal"], task["mass"], task["dyn"])
    if opt is None:
        print(f"{j:<5} {task['name']:<30} OPTIMIZE BASARISIZ")
        results_log.append({**task, "status": "fail_opt"})
        continue

    # -- 2. CAD uret (subprocess) ---------------------------
    cad_status = "skip"
    if not args.no_cad:
        cad_cmd = [
            sys.executable,
            str(HERE / "04_generate_cad.py"),
            "--arm_len",   str(opt["arm_len"]),
            "--arm_w",     str(opt["arm_w"]),
            "--thick",     str(task["thick"]),
            "--profile_h", str(task["profile_h"]),
            "--profile",   task["profile"],
            "--flange_h",  str(opt["flange_h"]),
            "--gusset_t",  str(opt["gusset_t"]),
            "--material",  opt["material"],
            "--vesa",      task["vesa"],
            "--name",      task["name"],
        ]
        try:
            r = subprocess.run(cad_cmd, capture_output=True, timeout=90,
                               encoding="utf-8", errors="ignore")
            cad_status = "OK" if r.returncode == 0 else "cad_fail"
        except subprocess.TimeoutExpired:
            cad_status = "timeout"
        except Exception as e:
            cad_status = f"err:{e}"

        # Dosyalari batch_output'a tasiy
        for ext in [".step", ".stl", "_drawing.png"]:
            src = HERE / "cad_output" / f"{task['name']}{ext}"
            if src.exists():
                shutil.copy2(src, out_dir / src.name)

    elapsed = time.time() - t_task
    status  = cad_status if not args.no_cad else "opt_only"

    print(f"{j:<5} {task['name']:<30} {opt['material']:>12} "
          f"{opt['sigma_MPa']:>7.1f} {opt['defl_mm']:>7.3f} "
          f"{opt['sf']:>6.2f} {opt['mass_g']:>7.1f} {elapsed:>5.1f}s")

    results_log.append({
        **task,
        **opt,
        "status": status,
        "time_s": round(elapsed, 1),
    })

# ══════════════════════════════════════════════
# RAPOR
# ══════════════════════════════════════════════
import csv

ok = [r for r in results_log if r.get("status") in ("OK", "opt_only")]
t_total = time.time() - t_batch

print(f"\n{'='*55}")
print(f"  BATCH TAMAMLANDI")
print(f"{'='*55}")
print(f"  Toplam          : {total}")
print(f"  Basarili        : {len(ok)}")
print(f"  Toplam sure     : {t_total:.0f}s ({t_total/total:.1f}s/gorev)")
print(f"  Cikti klasoru   : {out_dir}/")

csv_path = out_dir / "batch_report.csv"
if results_log:
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results_log[0].keys()))
        writer.writeheader()
        writer.writerows(results_log)
    print(f"  CSV rapor       : {csv_path}")

# En iyi tasarimlar
def show_top5(label, key, reverse=False):
    ranked = sorted([r for r in ok if r.get(key)], key=lambda x: x[key], reverse=reverse)
    print(f"\n  {label}")
    print(f"  {'Ad':<30} {'Profil':>8} {'Mat':>12} {key:>10}")
    for r in ranked[:5]:
        print(f"  {r['name']:<30} {r['profile']:>8} {r['material']:>12} {r[key]:>10.2f}")

show_top5("EN HAFIF 5", "mass_g",  reverse=False)
show_top5("EN GUVENLI 5", "sf",    reverse=True)
show_top5("EN UCUZ 5",  "cost_idx",reverse=False)
print(f"\n{'='*55}")

if not args.no_cad:
    step_files = list(out_dir.glob("*.step"))
    print(f"\n  {len(step_files)} STEP dosyasi uretildi: {out_dir}/*.step")
