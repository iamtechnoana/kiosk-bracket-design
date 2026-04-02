"""
Kiosk Braket - CalculiX Cozucu & Karsilastirici
=================================================
.inp dosyasini CalculiX ile cozar, sonuclari parse eder
ve surrogate model ile karsilastirir.

Kullanim:
  # CalculiX kurulduktan sonra:
  py 06c_ccx_run.py --inp fea_work/kiosk_bracket_lightweight.inp

  # Sadece sonuclari karsilastir (ccx zaten calistirilmissa):
  py 06c_ccx_run.py --inp fea_work/kiosk_bracket_lightweight.inp --compare_only
"""

import argparse
import subprocess
import re
import sys
import os
from pathlib import Path

import numpy as np
import joblib

HERE = Path(__file__).parent

parser = argparse.ArgumentParser()
parser.add_argument("--inp",          type=str, required=True)
parser.add_argument("--compare_only", action="store_true")
parser.add_argument("--ccx",          type=str, default="ccx",
                    help="CalculiX calistirici yolu (PATH'de yoksa tam yol verin)")
parser.add_argument("--material", type=str, default="Al6061")
parser.add_argument("--arm_len",  type=float, default=80.0)
parser.add_argument("--arm_w",    type=float, default=60.0)
parser.add_argument("--thick",    type=float, default=5.0)
parser.add_argument("--flange_h", type=float, default=100.0)
parser.add_argument("--mass",     type=float, default=15.0)
parser.add_argument("--dyn",      type=float, default=1.5)
args = parser.parse_args()

inp_path = Path(args.inp)
if not inp_path.is_absolute():
    inp_path = HERE / "fea_work" / inp_path
stem = inp_path.stem

print(f"\nCalculiX Cozucu & Karsilastirici")
print(f"{'='*50}")

# ══════════════════════════════════════════════
# CalculiX CALISTIR
# ══════════════════════════════════════════════
if not args.compare_only:
    print(f"CalculiX calistiriliyor: {inp_path.name}")
    ccx_input = str(inp_path.with_suffix(""))  # uzantisiz

    # CalculiX kurulu mu?
    ccx_available = False
    try:
        r = subprocess.run([args.ccx, "--version"],
                           capture_output=True, timeout=10)
        ccx_available = True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    if not ccx_available:
        print(f"\n  [UYARI] CalculiX bulunamadi.")
        print(f"  Kurulum:")
        print(f"    1. https://calculix.de/ adresinden indirin")
        print(f"    2. ccx.exe'yi PATH'e ekleyin veya bu scriptde tam yol belirtin:")
        print(f"       py 06c_ccx_run.py --inp {inp_path.name} --ccx C:/CalculiX/ccx.exe")
        print(f"\n  Alternatif: --compare_only ile sadece surrogate sonuclarina bakin.")
        print(f"\n  Surrogate tahminleri:")
    else:
        try:
            result = subprocess.run(
                [args.ccx, ccx_input],
                capture_output=True, text=True, timeout=300,
                cwd=str(inp_path.parent)
            )
            if result.returncode != 0:
                print(f"  CalculiX hatasi:\n{result.stderr[-500:]}")
            else:
                print(f"  Cozum tamamlandi.")
                # .frd dosyasi olusturuldu mu?
                frd_path = inp_path.with_suffix(".frd")
                if frd_path.exists():
                    print(f"  Sonuc dosyasi: {frd_path.name}")
        except subprocess.TimeoutExpired:
            print(f"  Cozum 5 dakikada tamamlanamadi.")

# ══════════════════════════════════════════════
# SURROGATE TAHMINLERI
# ══════════════════════════════════════════════
print(f"\nSurrogate model tahminleri (karsilastirma icin):")
print(f"{'-'*50}")

model_path = HERE / "models"
try:
    le         = joblib.load(model_path / "label_encoder.pkl")
    reg_stress = joblib.load(model_path / "reg_sigma_vm_MPa.pkl")
    scaler_s   = joblib.load(model_path / "scaler_sigma_vm_MPa.pkl")
    reg_defl   = joblib.load(model_path / "reg_deflection_mm.pkl")
    scaler_d   = joblib.load(model_path / "scaler_deflection_mm.pkl")
    reg_sf     = joblib.load(model_path / "reg_safety_factor.pkl")
    scaler_sf  = joblib.load(model_path / "scaler_safety_factor.pkl")

    mat_enc = le.transform([args.material])[0]
    X = np.array([[mat_enc, args.arm_len, args.arm_w, args.thick,
                   args.flange_h, 0, 0, args.mass, args.dyn]])

    sigma = reg_stress.predict(scaler_s.transform(X))[0]
    defl  = reg_defl.predict(scaler_d.transform(X))[0]
    sf    = reg_sf.predict(scaler_sf.transform(X))[0]

    print(f"  Malzeme       : {args.material}")
    print(f"  Kol: {args.arm_len:.0f}x{args.arm_w:.0f}x{args.thick:.1f} mm")
    print(f"  Yuk: {args.mass}kg x {args.dyn}g = {args.mass*9.81*args.dyn:.0f} N")
    print(f"{'-'*50}")
    print(f"  Surrogate  sigma_vm  : {sigma:.1f} MPa")
    print(f"  Surrogate  defleksiyon: {defl:.3f} mm")
    print(f"  Surrogate  SF        : {sf:.2f}")

except Exception as e:
    print(f"  Surrogate hatasi: {e}")

# ══════════════════════════════════════════════
# .FRD SONUC PARSE (CalculiX cikti dosyasi)
# ══════════════════════════════════════════════
frd_path = inp_path.with_suffix(".frd")
if frd_path.exists():
    print(f"\nCalculiX sonuclari parse ediliyor: {frd_path.name}")

    with open(frd_path, encoding="latin-1") as f:
        content = f.read()

    # Mises gerilmesi satirlarini bul
    # CalculiX .frd formati: -4 STRESS  ... satir bloklari
    mises_values = []
    disp_z = []

    lines = content.split("\n")
    in_mises = False
    in_disp  = False

    for line in lines:
        # Displacement blogu
        if "-4  DISP" in line:
            in_disp = True; in_mises = False; continue
        # Stress blogu
        if "-4  STRESS" in line or "-4  MISES" in line:
            in_mises = True; in_disp = False; continue
        if line.startswith(" -3"):
            in_disp = False; in_mises = False; continue

        if in_disp and line.startswith(" -1"):
            try:
                parts = line.split()
                # Node no, Ux, Uy, Uz
                if len(parts) >= 5:
                    disp_z.append(abs(float(parts[4])))
            except: pass

        if in_mises and line.startswith(" -1"):
            try:
                parts = line.split()
                # Von Mises son sutun olabilir
                mises_values.append(float(parts[-1]))
            except: pass

    if mises_values and disp_z:
        ccx_sigma = max(mises_values)
        ccx_defl  = max(disp_z) * 1000  # m -> mm (ccx mm cinsinden yazabilir)

        print(f"{'-'*50}")
        print(f"  CalculiX   sigma_max  : {ccx_sigma:.1f} MPa")
        print(f"  CalculiX   defleksiyon: {ccx_defl:.3f} mm")
        print(f"{'-'*50}")

        # Karsilastirma
        sigma_err = abs(ccx_sigma - sigma) / sigma * 100
        defl_err  = abs(ccx_defl - defl) / max(abs(defl), 0.001) * 100

        print(f"  Sigma sapma    : {sigma_err:.1f}%")
        print(f"  Defleksiyon sapma: {defl_err:.1f}%")

        if sigma_err < 20:
            print(f"\n  [OK] Surrogate model CalculiX ile uyumlu (sigma sapma < %20)")
        else:
            print(f"\n  [DIKKAT] Sigma sapma > %20 — mesh kalitesi veya model sinirini kontrol edin.")

        # Sonuclari kaydet
        out_dir = HERE / "validation_output"
        out_dir.mkdir(exist_ok=True)
        report = (
            f"CalculiX vs Surrogate Karsilastirma\n"
            f"{'='*40}\n"
            f"Dosya    : {frd_path.name}\n"
            f"Malzeme  : {args.material}\n"
            f"Geometri : L={args.arm_len} W={args.arm_w} T={args.thick}\n"
            f"Yuk      : {args.mass}kg x {args.dyn}g\n"
            f"{'='*40}\n"
            f"           {'Surrogate':>12} {'CalculiX':>12} {'Sapma%':>8}\n"
            f"Sigma(MPa) {sigma:>12.1f} {ccx_sigma:>12.1f} {sigma_err:>7.1f}%\n"
            f"Defl(mm)   {defl:>12.3f} {ccx_defl:>12.3f} {defl_err:>7.1f}%\n"
            f"SF         {sf:>12.2f} {'N/A':>12}\n"
        )
        (out_dir / f"ccx_compare_{stem}.txt").write_text(report, encoding="utf-8")
        print(f"  Rapor kaydedildi: validation_output/ccx_compare_{stem}.txt")
    else:
        print(f"  .frd dosyasindan sonuc parse edilemedi.")
        print(f"  CalculiX cikti formatini kontrol edin.")
else:
    if not args.compare_only:
        print(f"\n  .frd sonuc dosyasi bulunamadi.")
        print(f"  CalculiX kurulduktan sonra tekrar calistirin:")
        print(f"  py 06c_ccx_run.py --inp {inp_path.name}")

print(f"\n{'='*50}")
