# Kiosk Bracket — Generative Design Pipeline

AI-driven engineering optimization pipeline that generates structurally validated kiosk display brackets. Combines physics-based simulation, surrogate modeling, and evolutionary optimization to explore 8,000+ design candidates and find optimal solutions.

## What It Does

Given a screen weight and design goal, the pipeline:

1. **Generates** 8,000 physics-based synthetic bracket designs with full stress analysis
2. **Trains** a Gradient Boosting surrogate model to predict structural performance
3. **Optimizes** using differential evolution to find the best bracket geometry
4. **Outputs** parametric CAD models (STEP/STL) with engineering drawings

## Example Outputs

| Lightweight (15 kg) | Safety-First (15 kg) |
|---|---|
| ![lightweight](examples/kiosk_bracket_lightweight_drawing.png) | ![safe](examples/kiosk_bracket_safe_drawing.png) |

![FEA Validation](examples/fea_validation.png)

## Physics Model

All designs are validated against real engineering constraints:

- **Bending stress**: σ = M·c / I
- **Von Mises stress**: σ_vm = √(σ² + 3τ²)
- **Deflection**: δ = FL³ / 3EI
- **Safety factor**: SF = σ_yield / σ_vm ≥ 2.0
- **Max deflection**: ≤ 2.0 mm (critical for display applications)

## Usage

```bash
pip install -r requirements.txt

# 1. Generate synthetic data (8,000 bracket simulations)
python 01_generate_data.py

# 2. Train surrogate model
python 02_train_model.py

# 3. Optimize
python 03_optimize.py --mass 15 --goal lightweight   # lightest design
python 03_optimize.py --mass 25 --goal safe           # highest safety factor
python 03_optimize.py --mass 15 --goal cheap          # lowest cost
python 03_optimize.py --mass 15 --goal pareto         # all trade-offs

# 4. Generate CAD output (STEP + STL + drawing)
python 04_generate_cad.py

# 5. Batch export (all mass/goal/profile combinations)
python 05_batch_export.py

# 6. FEA validation (CalculiX)
python 06_fea_validation.py
```

## Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--mass`  | Screen weight [kg] | 15 |
| `--dyn`   | Dynamic coefficient (vibration) | 1.5 |
| `--goal`  | lightweight / safe / cheap / pareto | lightweight |

## Pipeline Architecture

```
01_generate_data.py   → Physics-based synthetic bracket generation (8,000 samples)
02_train_model.py     → Surrogate model training (Gradient Boosting)
03_optimize.py        → Differential evolution optimization
04_generate_cad.py    → Parametric CAD generation (FreeCAD)
05_batch_export.py    → Batch export across mass/goal/profile matrix
06_fea_validation.py  → FEA validation with CalculiX
```

## Tech Stack

- **Optimization**: SciPy differential evolution
- **ML**: scikit-learn Gradient Boosting (surrogate model)
- **CAD**: FreeCAD (parametric STEP/STL generation)
- **FEA**: CalculiX (structural validation)
- **Data**: pandas, NumPy
