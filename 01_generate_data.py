"""
Kiosk Braket Tasarımı — Sentetik Veri Üretici
=============================================
Kiosk ekran/panel montaj braketi için fizik tabanlı sentetik dataset üretir.

Braket geometrisi: L-tipi montaj braketi
  - Duvara/gövdeye bağlı yatay kol (horizontal arm)
  - Dikey flanş (vertical flange)
  - Opsiyonel takviye nervürü (gusset)

Yük senaryosu: Ekran ağırlığı + titreşim + güvenlik katsayısı
"""

import numpy as np
import pandas as pd
from pathlib import Path

# Tekrarlanabilirlik
np.random.seed(42)

N = 8000  # veri noktası sayısı

# ──────────────────────────────────────────────
# MALZEME KÜTÜPHANESİ
# ──────────────────────────────────────────────
materials = {
    "S235_steel": {
        "E": 210e9,        # Elastisite modülü [Pa]
        "yield": 235e6,    # Akma gerilmesi [Pa]
        "density": 7850,   # Yoğunluk [kg/m³]
        "cost_factor": 1.0
    },
    "Al6061": {
        "E": 69e9,
        "yield": 276e6,
        "density": 2700,
        "cost_factor": 2.8
    },
    "S355_steel": {
        "E": 210e9,
        "yield": 355e6,
        "density": 7850,
        "cost_factor": 1.4
    },
}

# ──────────────────────────────────────────────
# TASARIM PARAMETRELERİ (tasarım uzayı)
# ──────────────────────────────────────────────
mat_names  = np.random.choice(list(materials.keys()), N)
mat_E      = np.array([materials[m]["E"]      for m in mat_names])
mat_yield  = np.array([materials[m]["yield"]  for m in mat_names])
mat_rho    = np.array([materials[m]["density"] for m in mat_names])
mat_cost   = np.array([materials[m]["cost_factor"] for m in mat_names])

# Geometri [mm] — kiosk braketi için gerçekçi aralıklar
arm_length   = np.random.uniform(80,  300,  N)   # yatay kol uzunluğu
arm_width    = np.random.uniform(40,  120,  N)   # kol genişliği
thickness    = np.random.uniform(3,   12,   N)   # et kalınlığı
flange_h     = np.random.uniform(60,  200,  N)   # dikey flanş yüksekliği
has_gusset   = np.random.choice([0, 1], N, p=[0.4, 0.6])  # nervür var mı?
gusset_thick = np.where(has_gusset, np.random.uniform(3, 8, N), 0)

# Yük koşulları
screen_mass  = np.random.uniform(3,   35,   N)   # ekran ağırlığı [kg]
dyn_factor   = np.random.uniform(1.2, 2.0,  N)   # dinamik katsayı (titreşim, çarpma)
g            = 9.81

# ──────────────────────────────────────────────
# FİZİK HESAPLARI (etiketler buradan geliyor)
# ──────────────────────────────────────────────

# [m] birimine çevir
L  = arm_length  / 1000
W  = arm_width   / 1000
t  = thickness   / 1000
tg = gusset_thick / 1000

# Uygulanan yük [N]
F = screen_mass * g * dyn_factor

# Kesit özellikleri — dikdörtgen kesit (W x t)
I_arm = (W * t**3) / 12          # atalet momenti [m⁴]
c_arm = t / 2                    # nötr eksen uzaklığı [m]

# Moment (konsol kiriş — en kötü durum)
M_max = F * L                    # [N·m]

# Bending stress [MPa]
sigma_bending = (M_max * c_arm / I_arm) / 1e6

# Shear stress [MPa]
tau_shear = (1.5 * F / (W * t)) / 1e6

# Von Mises eşdeğer gerilme [MPa]
sigma_vm = np.sqrt(sigma_bending**2 + 3 * tau_shear**2)

# Uç defleksiyonu [mm]
deflection = (F * L**3) / (3 * mat_E * I_arm) * 1000

# Nervür etkisi: defleksiyonu ve gerilmeyi azaltır
# (basit ampirik model — nervür etkin rijitliği ~30-60% artırır)
gusset_factor = 1 - has_gusset * np.random.uniform(0.25, 0.50, N)
sigma_vm   = sigma_vm   * gusset_factor
deflection = deflection * gusset_factor

# Güvenlik katsayısı
safety_factor = (mat_yield / 1e6) / sigma_vm

# ──────────────────────────────────────────────
# KİTLE VE MALİYET
# ──────────────────────────────────────────────
# Kol hacmi + flanş hacmi + nervür hacmi (yaklaşık)
vol_arm    = L * W * t                                     # [m³]
vol_flange = (flange_h/1000) * W * t
vol_gusset = has_gusset * 0.5 * L * (flange_h/1000) * tg  # üçgen kesit

vol_total = vol_arm + vol_flange + vol_gusset
mass_kg   = vol_total * mat_rho
cost_idx  = mass_kg * mat_cost   # göreceli maliyet endeksi

# ──────────────────────────────────────────────
# ETİKETLEME — tasarım kabul kriterleri
# ──────────────────────────────────────────────
sf_ok          = safety_factor >= 2.0          # güvenlik katsayısı ≥ 2
deflection_ok  = deflection    <= 2.0          # max sehim ≤ 2mm (ekran için kritik)
stress_ok      = sigma_vm      <= (mat_yield / 1e6) / 2.0

valid = sf_ok & deflection_ok & stress_ok

# ──────────────────────────────────────────────
# DATASET
# ──────────────────────────────────────────────
df = pd.DataFrame({
    # Girdiler (tasarım değişkenleri)
    "material":       mat_names,
    "arm_length_mm":  arm_length,
    "arm_width_mm":   arm_width,
    "thickness_mm":   thickness,
    "flange_h_mm":    flange_h,
    "has_gusset":     has_gusset,
    "gusset_thick_mm":gusset_thick,
    "screen_mass_kg": screen_mass,
    "dynamic_factor": dyn_factor,

    # Çıktılar (fizik tabanlı)
    "sigma_vm_MPa":   sigma_vm.round(2),
    "deflection_mm":  deflection.round(4),
    "safety_factor":  safety_factor.round(3),
    "mass_kg":        mass_kg.round(4),
    "cost_index":     cost_idx.round(4),

    # Etiket
    "valid":          valid.astype(int),
})

out_path = Path(__file__).parent / "data"
out_path.mkdir(exist_ok=True)
df.to_csv(out_path / "bracket_synthetic.csv", index=False)

# ──────────────────────────────────────────────
# ÖZET
# ──────────────────────────────────────────────
print("=" * 50)
print(f"Toplam örnek      : {N}")
print(f"Geçerli tasarım   : {valid.sum()} ({valid.mean()*100:.1f}%)")
print(f"Geçersiz tasarım  : {(~valid).sum()} ({(~valid).mean()*100:.1f}%)")
print("-" * 50)
print(f"Sigma VM    : min:{sigma_vm.min():.1f}  max:{sigma_vm.max():.1f}  MPa")
print(f"Defleksiyon : min:{deflection.min():.3f}  max:{deflection.max():.3f}  mm")
print(f"Guvenlik    : min:{safety_factor.min():.2f}  max:{safety_factor.max():.2f}")
print(f"Kutle       : min:{mass_kg.min()*1000:.1f}  max:{mass_kg.max()*1000:.1f}  g")
print("=" * 50)
print(f"\nDataset kaydedildi: {out_path / 'bracket_synthetic.csv'}")
