"""
Kiosk Braket - CalculiX Mesh Uretici
======================================
STEP dosyasindan CalculiX icin hazir .inp mesh uretir.

  STEP -> Gmsh (tet mesh) -> meshio -> .inp (CalculiX formati)

Kullanim:
  py 06b_ccx_mesh.py --step cad_output/kiosk_bracket_lightweight.step
  py 06b_ccx_mesh.py --step cad_output/kiosk_bracket_lightweight.step --mesh_size 3
"""

import argparse
import sys
from pathlib import Path

import gmsh
import meshio
import numpy as np

HERE = Path(__file__).parent

parser = argparse.ArgumentParser()
parser.add_argument("--step",      type=str, required=True, help="STEP dosyasi yolu")
parser.add_argument("--mesh_size", type=float, default=4.0, help="Max eleman boyutu [mm]")
parser.add_argument("--order",     type=int,   default=2,   help="Eleman mertebesi (1 veya 2)")
args = parser.parse_args()

step_path = Path(args.step)
if not step_path.is_absolute():
    step_path = HERE / step_path
if not step_path.exists():
    print(f"HATA: STEP dosyasi bulunamadi: {step_path}")
    sys.exit(1)

out_dir = HERE / "fea_work"
out_dir.mkdir(exist_ok=True)
stem    = step_path.stem

print(f"\nCalculiX Mesh Uretici")
print(f"{'='*45}")
print(f"  STEP       : {step_path.name}")
print(f"  Mesh boyut : {args.mesh_size} mm")
print(f"  Eleman mer.: {args.order}. mertebe")
print(f"  Cikti      : {out_dir}/")
print(f"{'='*45}")

# ══════════════════════════════════════════════
# GMSH ILE MESH URET
# ══════════════════════════════════════════════
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 1)

print("Geometri yukleniyor (STEP - OCC kernel)...")
gmsh.model.add(stem)

# OpenCASCADE kernel ile STEP yukle (classifySurfaces yerine)
gmsh.model.occ.importShapes(str(step_path))
gmsh.model.occ.synchronize()

# Mesh boyutu — tum noktalara uygula
vols = gmsh.model.getEntities(3)
print(f"  Hacim sayisi: {len(vols)}")
if not vols:
    print("HATA: STEP dosyasindan hacim olusturulamadi.")
    gmsh.finalize()
    sys.exit(1)

gmsh.option.setNumber("Mesh.CharacteristicLengthMax", args.mesh_size)
gmsh.option.setNumber("Mesh.CharacteristicLengthMin", args.mesh_size * 0.25)
gmsh.option.setNumber("Mesh.Algorithm",   6)   # Frontal-Delaunay 2D
gmsh.option.setNumber("Mesh.Algorithm3D", 1)   # Delaunay 3D
gmsh.option.setNumber("Mesh.Optimize",    1)
gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)

print("3D mesh olusturuluyor...")
gmsh.model.mesh.generate(3)

if args.order == 2:
    gmsh.model.mesh.setOrder(2)
    print("  2. mertebe (C3D10) elemanlara yukseltildi")

# Eleman/dugum sayisi
entities = gmsh.model.getEntities(3)
n_nodes = len(gmsh.model.mesh.getNodes()[0])
n_elems = sum(len(gmsh.model.mesh.getElements(3, e[1])[1][0])
              for e in entities if gmsh.model.mesh.getElements(3, e[1])[1])
print(f"  Dugum sayisi  : {n_nodes:,}")
print(f"  Eleman sayisi : {n_elems:,}")

# Msh kaydet (ara format)
msh_path = out_dir / f"{stem}.msh"
gmsh.write(str(msh_path))
gmsh.finalize()
print(f"  Msh kaydedildi: {msh_path.name}")

# ══════════════════════════════════════════════
# MESHIO ILE .INP DONUSUMU
# ══════════════════════════════════════════════
print("\nCalculiX .inp formatina donusturuluyor...")
mesh = meshio.read(str(msh_path))

# Sadece 3D elemanlari tut (tet4 veya tet10)
cells_3d = []
for block in mesh.cells:
    if block.type in ("tetra", "tetra10"):
        cells_3d.append(block)

if not cells_3d:
    print("HATA: 3D eleman bulunamadi. Mesh boyutunu kontrol edin.")
    gmsh.finalize()
    sys.exit(1)

inp_mesh = meshio.Mesh(points=mesh.points, cells=cells_3d)

inp_path = out_dir / f"{stem}.inp"
meshio.abaqus.write(str(inp_path), inp_mesh)
print(f"  .inp kaydedildi: {inp_path.name}")

# ══════════════════════════════════════════════
# SINIR KOSU VE YUK KISMI EKLE
# ══════════════════════════════════════════════
# Flans yuzeyindeki dugumler -> ENCASTRE (ankastre)
# Kol ucu dugumler -> distributed load

print("\nSinir kosullari hesaplaniyor...")

pts = mesh.points  # [N, 3]

# Koordinat sinirlarindan yuzey tespiti
x_min = pts[:, 0].min()
x_max = pts[:, 0].max()
z_min = pts[:, 2].min()
z_max = pts[:, 2].max()

# Flans (X=x_min tarafi) — ankastre yuzey
tol = args.mesh_size * 0.5
fixed_mask = pts[:, 0] < x_min + tol
fixed_nodes = np.where(fixed_mask)[0] + 1  # 1-bazli indeks

# Kol ucu (X=x_max tarafi) — yuk uygulanacak
load_mask  = pts[:, 0] > x_max - tol
load_nodes = np.where(load_mask)[0] + 1

print(f"  Ankastre dugum : {len(fixed_nodes)}")
print(f"  Yuk dugumu     : {len(load_nodes)}")

# .inp dosyasina sinir kosullarini ekle
with open(inp_path, "a", encoding="utf-8") as f:
    # Ankastre dugum seti
    f.write("\n** --- SINIR KOSULLARI ---\n")
    f.write("*NSET, NSET=FIXED\n")
    for i, n in enumerate(fixed_nodes):
        f.write(f"{n}")
        f.write(",\n" if (i+1) % 10 == 0 else ", ")
    f.write("\n")

    # Yuk dugum seti
    f.write("*NSET, NSET=LOAD_FACE\n")
    for i, n in enumerate(load_nodes):
        f.write(f"{n}")
        f.write(",\n" if (i+1) % 10 == 0 else ", ")
    f.write("\n")

    f.write("\n** Malzeme (Al6061 - degistirilebilir)\n")
    f.write("*MATERIAL, NAME=AL6061\n")
    f.write("*ELASTIC\n")
    f.write("69000, 0.33\n")  # E[MPa], nu

    f.write("*SOLID SECTION, ELSET=EALL, MATERIAL=AL6061\n")
    f.write("\n")

    f.write("** Analiz adimi\n")
    f.write("*STEP\n")
    f.write("*STATIC\n")

    f.write("\n*BOUNDARY\n")
    f.write("FIXED, 1, 6\n")  # tum serbestlik dereceleri sabit

    # Ekran yuku (varsayilan: 15kg x 1.5g = 220N, -Z yonu)
    # Noktasal kuvvetler (load_nodes uzerine esit dagitilmis)
    F_total = 220.0  # [N]
    F_per_node = F_total / max(len(load_nodes), 1)
    f.write("\n*CLOAD\n")
    for n in load_nodes:
        f.write(f"{n}, 3, {-F_per_node:.4f}\n")  # 3 = Z dof, negatif = asagi

    f.write("\n*NODE FILE\n")
    f.write("U\n")
    f.write("*EL FILE\n")
    f.write("S, MISES\n")
    f.write("*END STEP\n")

print(f"  Sinir kosullari .inp dosyasina eklendi")

# Ozet
print(f"\n{'='*45}")
print(f"  MESH HAZIR")
print(f"{'='*45}")
print(f"  Dosya  : {inp_path}")
print(f"  Boyut  : {inp_path.stat().st_size / 1024:.0f} KB")
print(f"  Dugum  : {n_nodes:,}")
print(f"  Eleman : {n_elems:,}")
print(f"\nSimdi CalculiX ile calistirin:")
print(f"  ccx {(out_dir / stem).as_posix()}")
print(f"\nYa da Python ile:")
print(f"  py 06c_ccx_run.py --inp {inp_path.name}")
