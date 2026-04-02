"""
Kiosk Braket Tasarim - Otomatik CAD Uretici
============================================
STEP + STL + Teknik Cizim PNG uretir.

Profil Tipleri:
  flat    : Duz plaka (W x T)
  u_prof  : U / Kanal profil (W genis, H yuksek, T et)
  rhs     : Dikdortgen ici bos profil / RHS (W x H x T)
  l_prof  : L / Kose demiri (W yatay, H dikey, T et)

Kullanim:
  py 04_generate_cad.py --arm_len 150 --arm_w 60 --thick 4 --profile_h 60 --profile u_prof --vesa 100x100 --name kiosk_u

  py 03_optimize.py --mass 15 --goal lightweight > result.txt
  py 04_generate_cad.py --from_result result.txt --profile rhs --name auto_rhs
"""

import argparse
import math
import cadquery as cq
from pathlib import Path
import re

# ----------------------------------------------
# ARGUMAN PARSER
# ----------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--arm_len",   type=float, default=150.0, help="Kol uzunlugu [mm]")
parser.add_argument("--arm_w",     type=float, default=60.0,  help="Kol genisligi / flans genisligi [mm]")
parser.add_argument("--thick",     type=float, default=4.0,   help="Et kalinligi [mm]")
parser.add_argument("--profile_h", type=float, default=60.0,
                    help="Profil yuksekligi [mm] (flat icin T ile ayni, diger profiller icin H)")
parser.add_argument("--profile",   type=str,   default="flat",
                    choices=["flat", "u_prof", "rhs", "l_prof"],
                    help="Kesit tipi: flat | u_prof | rhs | l_prof")
parser.add_argument("--flange_h",  type=float, default=100.0, help="Duvar flans yuksekligi [mm]")
parser.add_argument("--gusset_t",  type=float, default=0.0,   help="Nervur kalinligi [mm], 0=yok")
parser.add_argument("--material",  type=str,   default="Al6061")
parser.add_argument("--hole_d",    type=float, default=8.0,   help="Duvar montaj deligi cap [mm]")
parser.add_argument("--vesa",      type=str,   default="100x100",
                    help="75x75 | 100x100 | 200x100 | 200x200 | 400x200 | 400x400 | none")
parser.add_argument("--name",      type=str,   default="kiosk_bracket")
parser.add_argument("--from_result", type=str, default=None)
args = parser.parse_args()

# ----------------------------------------------
# SONUC DOSYASINDAN PARAMETRE OKU
# ----------------------------------------------
if args.from_result:
    text = Path(args.from_result).read_text(encoding="utf-8", errors="ignore")
    def _ex(pat):
        m = re.search(pat, text)
        return float(m.group(1)) if m else None
    args.arm_len  = _ex(r"Kol uzunlugu\s*:\s*([\d.]+)") or args.arm_len
    args.arm_w    = _ex(r"Kol genisligi\s*:\s*([\d.]+)") or args.arm_w
    args.thick    = _ex(r"Et kalinligi\s*:\s*([\d.]+)")  or args.thick
    args.flange_h = _ex(r"Flans yuksekl\.\s*:\s*([\d.]+)") or args.flange_h
    mat_m = re.search(r"Malzeme\s*:\s*(\S+)", text)
    if mat_m:
        args.material = mat_m.group(1)
    print(f"Parametreler dosyadan okundu: {args.from_result}")

# ----------------------------------------------
# PARAMETRELER
# ----------------------------------------------
L   = args.arm_len
W   = args.arm_w      # flange genisligi (Y yonu)
T   = args.thick      # et kalinligi
H   = args.profile_h  # profil yuksekligi (Z yonu, yukari)
FH  = args.flange_h
GT  = args.gusset_t
HD  = args.hole_d
PRF = args.profile

# flat icin H = T (kalınlık)
if PRF == "flat":
    H = T

# ----------------------------------------------
# KESIT OZELLIKLERI — fizik hesabi icin
# Her profil icin: I (atalet momenti), c (NA uzakligi), A (alan)
# Yukleme: Z yonunde (dikey), bending about Y ekseni
# ----------------------------------------------
def section_properties(profile, W, H, T):
    """
    Dikey yuklemede bending about Y ekseni icin kesit ozellikleri.
    Dondurulen degerler metre cinsinden gelen mm inputuyla [mm^4, mm, mm^2].
    """
    if profile == "flat":
        # Duz plaka: W genis, T kalin (H=T)
        I = W * T**3 / 12
        c = T / 2
        A = W * T

    elif profile == "u_prof":
        # U-kanal: W genis, H yuksek, T et, alt kapali (kuvvet yukari basiyor)
        #   ___________
        #  |           |   <- ust flanşlar yok (U acik yukari)
        #  |           |   <- web (T kalin her iki yan)
        #  |___________|   <- alt tabla (T kalin)
        #
        # Dis dikdortgen: W x H
        # Ic dikdortgen: (W - 2T) x (H - T), altta T kalinca tabla
        A_out = W * H
        A_in  = (W - 2*T) * (H - T)
        A     = A_out - A_in
        # Ağırlık merkezi (alttan, simetrik)
        yc_out = H / 2
        yc_in  = T + (H - T) / 2
        yc = (A_out * yc_out - A_in * yc_in) / A
        # Steiner teoremi ile I
        I_out = W * H**3 / 12 + A_out * (yc_out - yc)**2
        I_in  = (W - 2*T) * (H - T)**3 / 12 + A_in * (yc_in - yc)**2
        I = I_out - I_in
        c = max(yc, H - yc)  # max fiber uzakligi

    elif profile == "rhs":
        # Ici bos dikdortgen (RHS / SHS)
        # Dis: W x H, ic: (W-2T) x (H-2T)
        A = W * H - (W - 2*T) * (H - 2*T)
        I = (W * H**3 - (W - 2*T) * (H - 2*T)**3) / 12
        c = H / 2

    elif profile == "l_prof":
        # L / kose demiri: yatay bacak W, dikey bacak H, T et kalinligi
        # Yatay bacak: (W x T), alt kenarda
        # Dikey bacak: (T x H), sol kenarda
        A_horiz = W * T
        A_vert  = T * (H - T)        # cakismayi engelle
        A       = A_horiz + A_vert
        yc_horiz = T / 2
        yc_vert  = T + (H - T) / 2
        yc = (A_horiz * yc_horiz + A_vert * yc_vert) / A
        I_horiz = W * T**3 / 12 + A_horiz * (yc_horiz - yc)**2
        I_vert  = T * (H - T)**3 / 12 + A_vert * (yc_vert - yc)**2
        I = I_horiz + I_vert
        c = max(yc, H - yc)
    else:
        raise ValueError(f"Bilinmeyen profil: {profile}")

    return I, c, A

I_mm4, c_mm, A_mm2 = section_properties(PRF, W, H, T)
I_m4  = I_mm4 * 1e-12   # mm^4 -> m^4
c_m   = c_mm  * 1e-3
L_m   = L     * 1e-3

# Malzeme ozellikleri (fizik hesabi)
MAT_E = {"S235_steel": 210e9, "S355_steel": 210e9, "Al6061": 69e9}
MAT_Y = {"S235_steel": 235e6, "S355_steel": 355e6, "Al6061": 276e6}
MAT_R = {"S235_steel": 7850,  "S355_steel": 7850,  "Al6061": 2700}
E  = MAT_E.get(args.material, 210e9)
Sy = MAT_Y.get(args.material, 235e6)
rho = MAT_R.get(args.material, 7850)

# Referans yuk (15 kg ekran, 1.5 dinamik katsayi)
F = 15 * 9.81 * 1.5
M = F * L_m
sigma_MPa  = (M * c_m / I_m4) / 1e6
defl_mm    = (F * L_m**3) / (3 * E * I_m4) * 1000
sf         = (Sy / 1e6) / sigma_MPa
mass_g     = A_mm2 * 1e-6 * L_m * rho * 1000  # gram (kol kismi)

# ----------------------------------------------
# VESA TABLOSU
# ----------------------------------------------
VESA_TABLE = {
    "75x75"  : ( 75,  75, 4, "< 19 inc"),
    "100x100": (100, 100, 4, "19-30 inc"),
    "200x100": (200, 100, 6, "30-40 inc"),
    "200x200": (200, 200, 6, "40-50 inc"),
    "400x200": (400, 200, 8, "50-60 inc"),
    "400x400": (400, 400, 8, "> 60 inc"),
    "none"   : None,
}
VESA_HD = {4: 4.5, 6: 6.5, 8: 9.0}

vesa_key = args.vesa.strip()
if vesa_key not in VESA_TABLE:
    vesa_key = "100x100"
vesa = VESA_TABLE[vesa_key]

# ----------------------------------------------
# EKRAN / DUVAR DELIK POZISYONLARI
# ----------------------------------------------
wall_holes = [
    (W * 0.25, FH * 0.25),
    (W * 0.25, FH * 0.75),
]

if vesa:
    vhx, vhy, vm, vtv = vesa
    screen_hole_d = VESA_HD[vm]
    cx, cy = L / 2, W / 2
    screen_holes = [
        (cx - vhx/2, cy - vhy/2),
        (cx + vhx/2, cy - vhy/2),
        (cx - vhx/2, cy + vhy/2),
        (cx + vhx/2, cy + vhy/2),
    ]
    margin = 10
    if vhx + 2*margin > L or vhy + 2*margin > W:
        print(f"[UYARI] Kol VESA {vesa_key} icin kucuk!")
        print(f"        Min uzunluk {vhx+2*margin:.0f} mm (var: {L:.0f}), "
              f"min genislik {vhy+2*margin:.0f} mm (var: {W:.0f})")
else:
    screen_holes  = [(L*0.25,W*0.25),(L*0.75,W*0.25),
                     (L*0.25,W*0.75),(L*0.75,W*0.75)]
    screen_hole_d = HD

# ----------------------------------------------
# KONSOL
# ----------------------------------------------
PROFILE_NAMES = {
    "flat"  : "Duz Plaka",
    "u_prof": "U-Kanal Profil",
    "rhs"   : "RHS (Ici Bos)",
    "l_prof": "L-Kose Demiri",
}
print(f"\nKiosk Braket CAD Uretici")
print(f"{'='*50}")
print(f"  Profil tipi   : {PROFILE_NAMES[PRF]} ({PRF})")
print(f"  Malzeme       : {args.material}")
print(f"  Kol uzunlugu  : {L:.1f} mm")
print(f"  Kol genisligi : {W:.1f} mm")
print(f"  Et kalinligi  : {T:.2f} mm")
print(f"  Profil yuksek.: {H:.1f} mm")
print(f"  Flans yuksekl.: {FH:.1f} mm")
print(f"  Nervur        : {'Evet ' + str(GT) + ' mm' if GT > 1 else 'Hayir'}")
if vesa:
    print(f"  VESA          : {vesa_key} | M{vm} | {vtv}")
print(f"{'-'*50}")
print(f"  I (atalet)    : {I_mm4:.1f} mm^4")
print(f"  Kesit alani   : {A_mm2:.1f} mm^2")
print(f"  Sigma VM      : {sigma_MPa:.1f} MPa  (15kg@1.5g)")
print(f"  Defleksiyon   : {defl_mm:.3f} mm")
print(f"  Guvenlik SF   : {sf:.2f}")
print(f"  Kol kutlesi   : {mass_g:.1f} g")
print(f"{'='*50}")

# ----------------------------------------------
# CAD MODEL — kesit tipine gore geometri
# ----------------------------------------------
print("CAD modeli olusturuluyor...")

def make_arm(profile, L, W, H, T):
    """Kesit tipine gore kol geometrisi uretir."""

    if profile == "flat":
        arm = (
            cq.Workplane("XY")
            .box(L, W, T)
            .translate((L/2, W/2, T/2))
        )

    elif profile == "u_prof":
        # Dis kabuk
        outer = (
            cq.Workplane("XY")
            .box(L, W, H)
            .translate((L/2, W/2, H/2))
        )
        # Ic bosluk (ust acik, T kadar duvar birakir)
        inner = (
            cq.Workplane("XY")
            .box(L, W - 2*T, H - T)
            .translate((L/2, W/2, T + (H-T)/2))
        )
        arm = outer.cut(inner)

    elif profile == "rhs":
        outer = (
            cq.Workplane("XY")
            .box(L, W, H)
            .translate((L/2, W/2, H/2))
        )
        inner = (
            cq.Workplane("XY")
            .box(L, W - 2*T, H - 2*T)
            .translate((L/2, W/2, H/2))
        )
        arm = outer.cut(inner)

    elif profile == "l_prof":
        # Yatay bacak (taban, W genisliginde)
        horiz = (
            cq.Workplane("XY")
            .box(L, W, T)
            .translate((L/2, W/2, T/2))
        )
        # Dikey bacak (sol kenar, T genisliginde H yuksekliginde)
        vert = (
            cq.Workplane("XY")
            .box(L, T, H)
            .translate((L/2, T/2, H/2))
        )
        arm = horiz.union(vert)

    return arm

arm = make_arm(PRF, L, W, H, T)

# VESA / ekran montaj delikleri (kolun ust yuzeyinden)
top_z = H  # profil ustu
for (hx, hy) in screen_holes:
    arm = (
        arm
        .faces(">Z")
        .workplane()
        .pushPoints([(hx - L/2, hy - W/2)])
        .hole(screen_hole_d)
    )

# Dikey flans (duvara baglanti — daima duz plaka)
flange = (
    cq.Workplane("YZ")
    .box(FH, W, T)
    .translate((T/2, W/2, -FH/2 + T/2))
)
for (fy, fz) in wall_holes:
    flange = (
        flange
        .faces("<X")
        .workplane()
        .pushPoints([(fy - W/2, fz - FH/2)])
        .hole(HD)
    )

bracket = arm.union(flange)

# Nervur (flat ve l_prof disinda anlamli)
if GT > 1.0:
    gusset = (
        cq.Workplane("XZ")
        .move(0, 0)
        .lineTo(L * 0.6, 0)
        .lineTo(0, -FH * 0.6)
        .close()
        .extrude(GT)
        .translate((0, W/2 - GT/2, T/2))
    )
    bracket = bracket.union(gusset)

# ----------------------------------------------
# DOSYA KAYDET
# ----------------------------------------------
out_dir = Path(__file__).parent / "cad_output"
out_dir.mkdir(exist_ok=True)
name = args.name

step_path = out_dir / f"{name}.step"
cq.exporters.export(bracket, str(step_path))
print(f"  STEP kaydedildi : {step_path}")

stl_path = out_dir / f"{name}.stl"
cq.exporters.export(bracket, str(stl_path))
print(f"  STL  kaydedildi : {stl_path}")

# ----------------------------------------------
# TEKNIK CIZIM (4 panel)
# ----------------------------------------------
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.patches import Polygon
    import numpy as np

    fig = plt.figure(figsize=(20, 8))
    fig.patch.set_facecolor("#F8F9FA")
    fig.suptitle(
        f"Kiosk Braket - Teknik Cizim\n"
        f"Profil: {PROFILE_NAMES[PRF]} | Malzeme: {args.material} | "
        f"VESA: {vesa_key} | SF={sf:.2f} | defl={defl_mm:.2f} mm",
        fontsize=12, fontweight="bold", y=0.99
    )

    ax1 = fig.add_subplot(141)  # On gorunum
    ax2 = fig.add_subplot(142)  # Yan gorunum
    ax3 = fig.add_subplot(143)  # Ust gorunum / delik duzeni
    ax4 = fig.add_subplot(144)  # Kesit gorunumu (YZ duzlemi)

    C_KOL   = "#AED6F1"
    C_FLANS = "#85C1E9"
    C_SCRN  = "#E74C3C"
    C_WALL  = "#27AE60"
    C_NERV  = "#5DADE2"
    C_PROF  = "#F39C12"

    def dim_h(ax, x1, x2, y, label, off=10):
        ax.annotate("", xy=(x2,y-off), xytext=(x1,y-off),
                    arrowprops=dict(arrowstyle="<->", color="#444", lw=1))
        ax.text((x1+x2)/2, y-off-3, label, ha="center", va="top",
                fontsize=7.5, color="#222")

    def dim_v(ax, y1, y2, x, label, off=10):
        ax.annotate("", xy=(x+off,y2), xytext=(x+off,y1),
                    arrowprops=dict(arrowstyle="<->", color="#444", lw=1))
        ax.text(x+off+2, (y1+y2)/2, label, ha="left", va="center",
                fontsize=7.5, color="#222", rotation=90)

    # -- Panel 1: On gorunum (XZ) ------------------
    ax1.set_title("On Gorunum", fontweight="bold")
    ax1.set_facecolor("#FAFAFA")
    ax1.set_aspect("equal")

    # Kol (profil yuksekliginde goster)
    ax1.add_patch(mpatches.Rectangle((0,0), L, H,
                  lw=1.5, ec="#1A1A2E", fc=C_KOL, alpha=0.85))
    # Flans
    ax1.add_patch(mpatches.Rectangle((0,-FH+T), T, FH,
                  lw=1.5, ec="#1A1A2E", fc=C_FLANS, alpha=0.85))
    # Nervur
    if GT > 1:
        ax1.fill([T, L*0.6, T, T], [H, H, H-FH*0.6, H],
                 color=C_NERV, alpha=0.5, lw=1, ec="#1A1A2E")
        ax1.text(L*0.2, H - FH*0.2, "Nervur", fontsize=7, color="#1A6EA3")

    for (hx, _) in screen_holes[:2]:
        ax1.add_patch(plt.Circle((hx, H/2), screen_hole_d/2, color=C_SCRN, zorder=5))
    for (_, fz) in wall_holes:
        ax1.add_patch(plt.Circle((T/2, fz-FH/2), HD/2, color=C_WALL, zorder=5))

    dim_h(ax1, 0, L,   0,  f"L={L:.0f} mm")
    dim_v(ax1, -FH+T, H, L, f"FH={FH:.0f}+{H:.0f} mm")
    dim_h(ax1, 0, T,   H,  f"t={T:.1f}", off=-6)

    ax1.set_xlim(-20, L+35); ax1.set_ylim(-FH-20, H+30)
    ax1.set_xlabel("X [mm]"); ax1.set_ylabel("Z [mm]")
    ax1.grid(True, alpha=0.3)
    ax1.legend(handles=[
        mpatches.Patch(color=C_KOL,  label="Kol"),
        mpatches.Patch(color=C_FLANS,label="Flans"),
        mpatches.Patch(color=C_SCRN, label="VESA"),
        mpatches.Patch(color=C_WALL, label="Duvar"),
    ], fontsize=7, loc="upper right")

    # -- Panel 2: Yan gorunum (YZ) -----------------
    ax2.set_title("Yan Gorunum", fontweight="bold")
    ax2.set_facecolor("#FAFAFA")
    ax2.set_aspect("equal")

    ax2.add_patch(mpatches.Rectangle((0,0), W, H,
                  lw=1.5, ec="#1A1A2E", fc=C_KOL, alpha=0.85))
    ax2.add_patch(mpatches.Rectangle((0,-FH+T), T, FH,
                  lw=1.5, ec="#1A1A2E", fc=C_FLANS, alpha=0.85))
    for (_, hy) in screen_holes[:2]:
        ax2.add_patch(plt.Circle((hy, H/2), screen_hole_d/2, color=C_SCRN, zorder=5))

    dim_h(ax2, 0, W, 0,   f"W={W:.0f} mm")
    dim_v(ax2, 0, H, W,   f"H={H:.0f} mm")
    dim_v(ax2, -FH+T, T, W+35, f"FH={FH:.0f} mm")

    ax2.set_xlim(-15, W+55); ax2.set_ylim(-FH-20, H+30)
    ax2.set_xlabel("Y [mm]"); ax2.set_ylabel("Z [mm]")
    ax2.grid(True, alpha=0.3)

    # -- Panel 3: Ust gorunum / VESA delik duzeni --
    ax3.set_title("Ust Gorunum - Delik Duzeni", fontweight="bold")
    ax3.set_facecolor("#FAFAFA")
    ax3.set_aspect("equal")

    ax3.add_patch(mpatches.Rectangle((0,0), L, W,
                  lw=1.5, ec="#1A1A2E", fc=C_KOL, alpha=0.6))

    # VESA delik cerceveleri (nokta cizgi)
    if vesa:
        vhx, vhy = vesa[0], vesa[1]
        cx, cy = L/2, W/2
        rect_vesa = mpatches.Rectangle(
            (cx-vhx/2, cy-vhy/2), vhx, vhy,
            lw=1, ec="#E74C3C", fc="none", ls="--", zorder=3
        )
        ax3.add_patch(rect_vesa)
        ax3.text(cx, cy-vhy/2-4, f"VESA {vesa_key}", ha="center",
                 fontsize=7, color="#E74C3C")

    for (hx, hy) in screen_holes:
        ax3.add_patch(plt.Circle((hx, hy), screen_hole_d/2, color=C_SCRN, zorder=5))
        vm_label = vesa[2] if vesa else int(screen_hole_d)
        ax3.text(hx, hy, f"M{vm_label}", ha="center", va="center",
                 fontsize=6, color="white", fontweight="bold")

    ax3.set_xlim(-15, L+20); ax3.set_ylim(-15, W+20)
    ax3.set_xlabel("X [mm]"); ax3.set_ylabel("Y [mm]")
    ax3.grid(True, alpha=0.3)

    info = (
        f"Malzeme : {args.material}\n"
        f"Profil  : {PROFILE_NAMES[PRF]}\n"
        f"L={L:.0f} W={W:.0f} H={H:.0f} T={T:.1f} mm\n"
        f"I = {I_mm4:.0f} mm^4\n"
        + (f"VESA = {vesa_key}\n" if vesa else "")
        + f"SF   = {sf:.2f} | defl = {defl_mm:.2f} mm"
    )
    ax3.text(0.02, 0.02, info, transform=ax3.transAxes,
             fontsize=7.5, va="bottom",
             bbox=dict(boxstyle="round", fc="wheat", alpha=0.85))

    # -- Panel 4: Kesit gorunumu (YZ duzlemi) ------
    ax4.set_title(f"Kesit: {PROFILE_NAMES[PRF]}", fontweight="bold")
    ax4.set_facecolor("#FAFAFA")
    ax4.set_aspect("equal")

    def draw_section(ax, profile, W, H, T):
        """Profil kesitini ciz (YZ duzlemi: Y yatay, Z dikey)."""
        if profile == "flat":
            ax.add_patch(mpatches.Rectangle((0, 0), W, T,
                         lw=2, ec="#1A1A2E", fc=C_PROF, alpha=0.9))
            ax.text(W/2, T/2, f"{W:.0f}x{T:.1f}", ha="center",
                    va="center", fontsize=8, fontweight="bold")

        elif profile == "u_prof":
            # Dis kutu
            ax.add_patch(mpatches.Rectangle((0, 0), W, H,
                         lw=2, ec="#1A1A2E", fc=C_PROF, alpha=0.9))
            # Ic bosluk
            ax.add_patch(mpatches.Rectangle((T, T), W-2*T, H-T,
                         lw=1.5, ec="#1A1A2E", fc="#FAFAFA"))
            ax.text(W/2, T/2, f"t={T:.1f}", ha="center", va="center",
                    fontsize=7, color="#333")
            ax.annotate("", xy=(W, H/2), xytext=(W+10, H/2))

        elif profile == "rhs":
            ax.add_patch(mpatches.Rectangle((0, 0), W, H,
                         lw=2, ec="#1A1A2E", fc=C_PROF, alpha=0.9))
            ax.add_patch(mpatches.Rectangle((T, T), W-2*T, H-2*T,
                         lw=1.5, ec="#1A1A2E", fc="#FAFAFA"))
            ax.text(W/2, T/2, f"t={T:.1f}", ha="center", va="center",
                    fontsize=7, color="#333")

        elif profile == "l_prof":
            # Yatay bacak
            ax.add_patch(mpatches.Rectangle((0, 0), W, T,
                         lw=2, ec="#1A1A2E", fc=C_PROF, alpha=0.9))
            # Dikey bacak
            ax.add_patch(mpatches.Rectangle((0, T), T, H-T,
                         lw=2, ec="#1A1A2E", fc=C_PROF, alpha=0.9))
            ax.text(T/2, H*0.6, f"t={T:.1f}", ha="left", va="center",
                    fontsize=7, color="#333")

        # Agirlik merkezi cizgisi
        _, yc_disp, _ = section_properties(profile, W, H, T)
        ax.axhline(yc_disp, color="#E74C3C", ls="--", lw=1.5, alpha=0.8, label=f"NA z={yc_disp:.1f}")
        ax.scatter([W/2], [yc_disp], color="#E74C3C", s=60, zorder=10)

        # Boyutlandirma
        dim_h(ax, 0, W, 0,  f"W={W:.0f}")
        dim_v(ax, 0, H, W,  f"H={H:.0f}")

    draw_section(ax4, PRF, W, H, T)

    ax4.set_xlim(-15, W+40)
    ax4.set_ylim(-15, H+25)
    ax4.set_xlabel("Y [mm]")
    ax4.set_ylabel("Z [mm]")
    ax4.grid(True, alpha=0.3)

    # Kesit metrikleri
    ax4.text(0.02, 0.98,
             f"I = {I_mm4:.1f} mm^4\n"
             f"A = {A_mm2:.1f} mm^2\n"
             f"c = {c_mm:.1f} mm (NA)\n"
             f"W_el = {I_mm4/c_mm:.1f} mm^3",
             transform=ax4.transAxes, fontsize=8, va="top",
             bbox=dict(boxstyle="round", fc="#EBF5FB", alpha=0.9))

    ax4.legend(fontsize=7, loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    png_path = out_dir / f"{name}_drawing.png"
    plt.savefig(str(png_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Teknik cizim    : {png_path}")

except Exception as e:
    import traceback
    print(f"  Cizim hatasi    : {e}")
    traceback.print_exc()

print(f"\nTamamlandi! Ciktiler: {out_dir}/")
print(f"  -> STEP: SolidWorks / Fusion 360 / FreeCAD ile acin")
print(f"  -> STL : Slicer veya render icin kullanin")
