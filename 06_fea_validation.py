"""
Kiosk Braket - FEA Dogrulama Katmanlari
=========================================
Uc katmanli dogrulama mimarisi:

  Katman 1 (bu dosya): Analitik FEA (kapali form)
    - Euler-Bernoulli kiriş teorisi
    - Castigliano teoremi (defleksiyon)
    - Von Mises kriteri
    -> Surrogate modelle karsilastirir, sapma analizi yapar

  Katman 2 (06b_ccx_mesh.py): CalculiX meshlemesi
    - STEP -> Gmsh -> .inp mesh
    -> CalculiX kuruluysa calisir

  Katman 3 (06c_ccx_run.py): CalculiX cozucu
    - Sinir kosullari, yuk uygulama
    - Sonuc parse + karsilastirma raporu

Kullanim:
  py 06_fea_validation.py                         # tum test noktalari
  py 06_fea_validation.py --n 200                 # 200 rasgele nokta
  py 06_fea_validation.py --profile u_prof        # sadece u_prof filtrele
"""

import argparse
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

HERE = Path(__file__).parent

parser = argparse.ArgumentParser()
parser.add_argument("--n",       type=int, default=500, help="Test nokta sayisi")
parser.add_argument("--profile", type=str, default="all",
                    choices=["all", "flat", "u_prof", "rhs", "l_prof"])
parser.add_argument("--seed",    type=int, default=42)
args = parser.parse_args()

# ----------------------------------------------
# KATMAN 1: ANALITIK FEA (referans degerleri)
# ----------------------------------------------

def I_section(profile, W, H, T):
    """
    Profil tipine gore atalet momenti [mm^4] ve NA uzakligi [mm].
    Duzlem-ici bending (Z yonunde yuk, Y ekseni etrafinda bending).
    """
    if profile == "flat":
        return W * T**3 / 12,  T / 2

    elif profile == "u_prof":
        A_out = W * H
        A_in  = (W - 2*T) * (H - T)
        A     = A_out - A_in
        yc_out = H / 2
        yc_in  = T + (H - T) / 2
        yc = (A_out * yc_out - A_in * yc_in) / A
        I_out = W * H**3 / 12 + A_out * (yc_out - yc)**2
        I_in  = (W - 2*T) * (H - T)**3 / 12 + A_in * (yc_in - yc)**2
        return I_out - I_in,  max(yc, H - yc)

    elif profile == "rhs":
        I = (W * H**3 - (W - 2*T) * (H - 2*T)**3) / 12
        return I,  H / 2

    elif profile == "l_prof":
        A_h = W * T
        A_v = T * (H - T)
        A   = A_h + A_v
        yc  = (A_h * T/2 + A_v * (T + (H-T)/2)) / A
        I_h = W * T**3 / 12 + A_h * (T/2 - yc)**2
        I_v = T * (H-T)**3 / 12 + A_v * (T + (H-T)/2 - yc)**2
        return I_h + I_v,  max(yc, H - yc)

    return W * T**3 / 12, T / 2  # fallback

def analytic_fea(row):
    """
    Tek bir tasarim noktasi icin analitik FEA.
    Konsol kiriş modeli (en kotu durum), statik.
    """
    L  = row["arm_length_mm"] / 1000      # [m]
    W  = row["arm_width_mm"]  / 1000
    T  = row["thickness_mm"]  / 1000
    F  = row["screen_mass_kg"] * 9.81 * row["dynamic_factor"]
    E  = row["E"]              # [Pa]
    Sy = row["yield_strength"] # [Pa]

    # Profil (dataset flat kabul eder — surrogate da flat ile egitildi)
    # Analitik tarafta da flat kullaniriz (1-1 karsilastirma icin)
    H = T  # flat profil
    I_mm4, c_mm = I_section("flat", W*1000, H*1000, T*1000)
    I = I_mm4 * 1e-12   # [m^4]
    c = c_mm  * 1e-3

    # Bending moment (konsol uc yuk)
    M = F * L

    # Normal gerilme [Pa]
    sigma_b = M * c / I

    # Kayma gerilmesi (dikdortgen kesit: tau_max = 1.5 * V/A)
    A = W * T
    tau    = 1.5 * F / A

    # Von Mises [MPa]
    sigma_vm = np.sqrt(sigma_b**2 + 3 * tau**2) / 1e6

    # Defleksiyon - Castigliano / Euler-Bernoulli konsol [mm]
    delta = (F * L**3) / (3 * E * I) * 1000

    # Guvenlik katsayisi
    sf = (Sy / 1e6) / sigma_vm

    return sigma_vm, delta, sf

# ----------------------------------------------
# SURROGATE MODEL YUKLEME
# ----------------------------------------------
print("Surrogate modeller yukleniyor...")
model_path = HERE / "models"
le         = joblib.load(model_path / "label_encoder.pkl")
reg_stress = joblib.load(model_path / "reg_sigma_vm_MPa.pkl")
scaler_s   = joblib.load(model_path / "scaler_sigma_vm_MPa.pkl")
reg_defl   = joblib.load(model_path / "reg_deflection_mm.pkl")
scaler_d   = joblib.load(model_path / "scaler_deflection_mm.pkl")
reg_sf     = joblib.load(model_path / "reg_safety_factor.pkl")
scaler_sf  = joblib.load(model_path / "scaler_safety_factor.pkl")

FEATURES = [
    "material_enc", "arm_length_mm", "arm_width_mm", "thickness_mm",
    "flange_h_mm", "has_gusset", "gusset_thick_mm", "screen_mass_kg", "dynamic_factor",
]

MAT_E  = {"S235_steel": 210e9, "S355_steel": 210e9, "Al6061": 69e9}
MAT_SY = {"S235_steel": 235e6, "S355_steel": 355e6, "Al6061": 276e6}

def surrogate_predict(row):
    X = np.array([[row[f] for f in FEATURES]])
    s = reg_stress.predict(scaler_s.transform(X))[0]
    d = reg_defl.predict(scaler_d.transform(X))[0]
    sf= reg_sf.predict(scaler_sf.transform(X))[0]
    return s, d, sf

# ----------------------------------------------
# TEST NOKTALARI OLUSTUR
# ----------------------------------------------
print("Test noktalari olusturuluyor...")

# Sentetik veriyi kullan (gercek fizik formul + rasgele ornekleme)
np.random.seed(args.seed)
N = args.n

mat_names = np.random.choice(list(MAT_E.keys()), N)
df = pd.DataFrame({
    "material":        mat_names,
    "material_enc":    le.transform(mat_names),
    "E":               [MAT_E[m]  for m in mat_names],
    "yield_strength":  [MAT_SY[m] for m in mat_names],
    "arm_length_mm":   np.random.uniform(80,  300, N),
    "arm_width_mm":    np.random.uniform(40,  120, N),
    "thickness_mm":    np.random.uniform(3,   12,  N),
    "flange_h_mm":     np.random.uniform(60,  200, N),
    "has_gusset":      np.zeros(N),
    "gusset_thick_mm": np.zeros(N),
    "screen_mass_kg":  np.random.uniform(3,   35,  N),
    "dynamic_factor":  np.random.uniform(1.2, 2.0, N),
})

# ----------------------------------------------
# HER NOKTA ICIN: ANALITIK + SURROGATE
# ----------------------------------------------
print(f"  {N} nokta icin dogrulama hesaplaniyor...")

analytic_sigma, analytic_defl, analytic_sf   = [], [], []
surrogate_sigma, surrogate_defl, surrogate_sf = [], [], []

for _, row in df.iterrows():
    a_s, a_d, a_sf = analytic_fea(row)
    s_s, s_d, s_sf = surrogate_predict(row)
    analytic_sigma.append(a_s);  surrogate_sigma.append(s_s)
    analytic_defl.append(a_d);   surrogate_defl.append(s_d)
    analytic_sf.append(a_sf);    surrogate_sf.append(s_sf)

df["an_sigma"] = analytic_sigma;  df["sr_sigma"] = surrogate_sigma
df["an_defl"]  = analytic_defl;   df["sr_defl"]  = surrogate_defl
df["an_sf"]    = analytic_sf;     df["sr_sf"]    = surrogate_sf

# ----------------------------------------------
# SAPMA METRIKLERI
# ----------------------------------------------

def metrics(ref, pred, name):
    ref  = np.array(ref)
    pred = np.array(pred)
    # Uç değerleri filtrele (analitik sonsuz SF gibi)
    mask = np.isfinite(ref) & np.isfinite(pred) & (ref > 0) & (ref < 1e6)
    ref, pred = ref[mask], pred[mask]

    mae  = np.mean(np.abs(pred - ref))
    rmse = np.sqrt(np.mean((pred - ref)**2))
    mape = np.mean(np.abs((pred - ref) / ref)) * 100
    # Pearson R
    r    = np.corrcoef(ref, pred)[0, 1]
    bias = np.mean(pred - ref)

    print(f"\n  {name}")
    print(f"    MAE  = {mae:.3f}")
    print(f"    RMSE = {rmse:.3f}")
    print(f"    MAPE = {mape:.1f}%")
    print(f"    R    = {r:.4f}")
    print(f"    Bias = {bias:+.3f}  ({'asiri tahmin' if bias > 0 else 'dusuk tahmin'})")
    return {"name": name, "MAE": mae, "RMSE": rmse, "MAPE": mape, "R": r, "Bias": bias,
            "ref": ref, "pred": pred}

print(f"\n{'='*55}")
print(f"  DOGRULAMA SONUCLARI (N={N})")
print(f"  Karsilastirma: Analitik FEA vs Surrogate Model")
print(f"{'='*55}")

m_sigma = metrics(df["an_sigma"], df["sr_sigma"], "Von Mises Gerilme [MPa]")
m_defl  = metrics(df["an_defl"],  df["sr_defl"],  "Defleksiyon [mm]")
m_sf    = metrics(df["an_sf"],    df["sr_sf"],    "Guvenlik Katsayisi")

# ----------------------------------------------
# SAPMA ANALIZI — tasarim kararini etkiler mi?
# ----------------------------------------------
print(f"\n{'-'*55}")
print(f"  TASARIM KARARI TUTARLILIGI")
print(f"{'-'*55}")

SF_LIMIT  = 2.0
DEFL_LIMIT = 2.0

an_valid = (df["an_sf"] >= SF_LIMIT) & (df["an_defl"] <= DEFL_LIMIT)
sr_valid = (df["sr_sf"] >= SF_LIMIT) & (df["sr_defl"] <= DEFL_LIMIT)

agree    = (an_valid == sr_valid).sum()
disagree = N - agree
fp = ((sr_valid) & (~an_valid)).sum()   # surrogate gecerli dedi, analitik hayir
fn = ((~sr_valid) & (an_valid)).sum()   # surrogate gecersiz dedi, analitik evet

print(f"  Toplam          : {N}")
print(f"  Ayni karar      : {agree}  ({agree/N*100:.1f}%)")
print(f"  Farkli karar    : {disagree} ({disagree/N*100:.1f}%)")
print(f"  Yalanci pozitif : {fp}  (surrogate fazla iyimser)")
print(f"  Yalanci negatif : {fn}  (surrogate fazla muhafazakar)")

if fp / N > 0.05:
    print(f"\n  [UYARI] Surrogate %{fp/N*100:.1f} oraninda asiri iyimser!")
    print(f"          Guvenlik marjini artirmayi dusunun.")
else:
    print(f"\n  [OK] Surrogate tutarli — tasarim kararlari guvenilebilir.")

# ----------------------------------------------
# GORSELLEŞTIRME — 6 panel
# ----------------------------------------------
print("\nGrafikler olusturuluyor...")

fig = plt.figure(figsize=(20, 12))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)
fig.patch.set_facecolor("#F8F9FA")
fig.suptitle(
    f"Surrogate Model FEA Dogrulamasi  |  N={N} nokta\n"
    f"Analitik FEA (Euler-Bernoulli) vs Makine Ogrenimi Surrogati",
    fontsize=13, fontweight="bold"
)

C1, C2 = "#2E86AB", "#E84855"

def scatter_panel(ax, ref, pred, xlabel, ylabel, title, unit=""):
    mask = np.isfinite(ref) & np.isfinite(pred) & (ref > 0) & (ref < 1e6)
    r, p = ref[mask], pred[mask]
    lim  = [min(r.min(), p.min())*0.9, max(r.max(), p.max())*1.05]
    err  = np.abs(p - r) / np.maximum(r, 1e-6) * 100  # % hata

    sc = ax.scatter(r, p, c=err, cmap="RdYlGn_r", alpha=0.5, s=12,
                    vmin=0, vmax=30)
    ax.plot(lim, lim, "k--", lw=1.5, alpha=0.7, label="1:1")
    plt.colorbar(sc, ax=ax, label="Hata %", fraction=0.04)

    # R² hesabi
    ss_res = np.sum((p - r)**2)
    ss_tot = np.sum((r - np.mean(r))**2)
    r2 = 1 - ss_res / ss_tot

    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(f"{xlabel} {unit}", fontsize=9)
    ax.set_ylabel(f"{ylabel} {unit}", fontsize=9)
    ax.set_title(title, fontweight="bold", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.text(0.05, 0.92, f"R²={r2:.4f}", transform=ax.transAxes,
            fontsize=9, color=C1, fontweight="bold")

def hist_panel(ax, ref, pred, title, unit=""):
    mask = np.isfinite(ref) & np.isfinite(pred) & (ref > 0) & (ref < 1e6)
    r, p = np.array(ref)[mask], np.array(pred)[mask]
    err  = (p - r) / np.maximum(r, 1e-6) * 100
    # Outlier clip
    err  = np.clip(err, -100, 100)

    ax.hist(err, bins=40, color=C1, alpha=0.75, edgecolor="white", lw=0.5)
    ax.axvline(0,  color="k",  lw=2,   ls="--", label="Sapma=0")
    ax.axvline(np.mean(err), color=C2, lw=1.5, ls="-",
               label=f"Ort={np.mean(err):.1f}%")
    ax.set_xlabel(f"Bagil Hata % [{unit}]", fontsize=9)
    ax.set_ylabel("Frekans", fontsize=9)
    ax.set_title(title, fontweight="bold", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    p5, p95 = np.percentile(err, 5), np.percentile(err, 95)
    ax.text(0.02, 0.92, f"P5={p5:.0f}%  P95={p95:.0f}%",
            transform=ax.transAxes, fontsize=8, color="#333")

# -- Satir 1: Scatter (Analitik vs Surrogate) --
scatter_panel(fig.add_subplot(gs[0,0]),
    df["an_sigma"].values, df["sr_sigma"].values,
    "Analitik", "Surrogate", "Von Mises Gerilme", "[MPa]")

scatter_panel(fig.add_subplot(gs[0,1]),
    df["an_defl"].values, df["sr_defl"].values,
    "Analitik", "Surrogate", "Defleksiyon", "[mm]")

scatter_panel(fig.add_subplot(gs[0,2]),
    df["an_sf"].values, df["sr_sf"].values,
    "Analitik", "Surrogate", "Guvenlik Katsayisi", "[-]")

# -- Satir 2: Hata Dagilimi --
hist_panel(fig.add_subplot(gs[1,0]),
    df["an_sigma"].values, df["sr_sigma"].values,
    "Gerilme Hata Dagilimi", "MPa")

hist_panel(fig.add_subplot(gs[1,1]),
    df["an_defl"].values, df["sr_defl"].values,
    "Defleksiyon Hata Dagilimi", "mm")

# -- Tasarim karari pizza grafigi --
ax_pie = fig.add_subplot(gs[1,2])
vals   = [agree, fp, fn]
labels = [f"Ayni Karar\n{agree} ({agree/N*100:.0f}%)",
          f"Yalanci Pozitif\n{fp} ({fp/N*100:.0f}%)",
          f"Yalanci Negatif\n{fn} ({fn/N*100:.0f}%)"]
colors = ["#2ECC71", "#E74C3C", "#F39C12"]
explode = [0, 0.08, 0.08]
ax_pie.pie(vals, labels=labels, colors=colors, explode=explode,
           autopct="", startangle=90,
           textprops={"fontsize": 8})
ax_pie.set_title("Tasarim Karari Tutarliligi", fontweight="bold", fontsize=10)

out_dir = HERE / "validation_output"
out_dir.mkdir(exist_ok=True)
png_path = out_dir / "fea_validation.png"
plt.savefig(str(png_path), dpi=150, bbox_inches="tight")
plt.close()
print(f"  Grafik kaydedildi: {png_path}")

# ----------------------------------------------
# CSV KAYIT
# ----------------------------------------------
csv_cols = ["material","arm_length_mm","arm_width_mm","thickness_mm",
            "screen_mass_kg","dynamic_factor",
            "an_sigma","sr_sigma","an_defl","sr_defl","an_sf","sr_sf"]
df[csv_cols].round(4).to_csv(out_dir / "validation_data.csv", index=False)

# ----------------------------------------------
# OZET RAPOR
# ----------------------------------------------
print(f"\n{'='*55}")
print(f"  SONUC OZETI")
print(f"{'='*55}")
print(f"  Gerilme MAPE  : {m_sigma['MAPE']:.1f}%  (hedef < 15%)")
print(f"  Defleksiyon R : {m_defl['R']:.4f}     (hedef > 0.90)")
print(f"  Karar tutarli : {agree/N*100:.1f}%  (hedef > 90%)")

overall_ok = (m_sigma['MAPE'] < 15 and m_defl['R'] > 0.90 and agree/N > 0.90)
if overall_ok:
    print(f"\n  [GECTI] Surrogate model dogru tasarim kararlari veriyor.")
    print(f"          Uretim oncesi 3-5 kritik nokta icin CalculiX")
    print(f"          veya FEA yazilimiyla son dogrulama onerilir.")
else:
    print(f"\n  [DIKKAT] Bazi metrikler hedef disi.")
    print(f"          Daha fazla egitim verisi veya daha karmasik model")
    print(f"          gerekebilir. CalculiX dogrulamasi onceliklendirilmeli.")

print(f"\n  Ciktilar: {out_dir}/")
print(f"{'='*55}")

# ----------------------------------------------
# CalculiX icin hazirlik notu
# ----------------------------------------------
ccx_note = out_dir / "calculix_setup_guide.txt"
ccx_note.write_text("""
CalculiX FEA Entegrasyon Rehberi
==================================
Bu dosya, analitik dogrulamadan sonraki adim olan
CalculiX ile tam 3D FEA entegrasyonu icin kilavuzdur.

GEREKSINIMLER:
--------------
1. CalculiX kurulumu:
   - Windows: https://calculix.de/ -> CalculiX GraphiX (CGX) + Solver (CCX)
   - Veya: winget install CalculiX

2. Python paketleri:
   py -m pip install gmsh meshio

CALISMA AKISI (kurulum sonrasi):
---------------------------------
1. STEP dosyasindan mesh uret:
   py 06b_ccx_mesh.py --step cad_output/kiosk_bracket.step

2. CalculiX input dosyasi olustur ve calistir:
   py 06c_ccx_run.py --inp kiosk_bracket.inp --force 220

3. Sonuclari parse et ve surrogate ile karsilastir:
   py 06c_ccx_run.py --compare

SINIR KOSULLARI (L-braket icin):
----------------------------------
- Flans yuzey: ENCASTRE (tam ankastre)
- Kol ucu: Distributed load = F/A [N/mm^2], -Z yonunde
- Malzeme: MAT_ELAST (E, nu=0.3)
- Analiz: *STATIC, LINEAR

BEKLENEN SONUC:
---------------
- Von Mises: FEA > Analitik (~%10-20 fark, stres konsantrasyonu)
- Defleksiyon: FEA ~ Analitik (kiriş teorisi iyi uyar)
- Kritik bolge: Kol-flans baglantisi (corner stress)
""", encoding="utf-8")
print(f"  CalculiX rehberi: {ccx_note}")
