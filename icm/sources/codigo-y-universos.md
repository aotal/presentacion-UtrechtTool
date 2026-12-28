---
type: source
description: Código fuente vivo de los operadores matemáticos (Kabsch SVD, refinador local, inversión de arco y fusión MAP+PVE) y mapa live/leftover/ghost.
tags: [live, codigo, verificacion]
status: verified (commit d1f7d71)
---

# Fuente: Código fuente clave (models.py, pose_refiner.py, needle_models.py)

- **Archivos raw:** `sources/raw/models.py` (`models_py`), `sources/raw/pose_refiner.py` (`refiner`), `sources/raw/needle_models.py` (`needle_py`), `sources/raw/MANUAL_TECNICO.md` (`manual`).
- **Universo:**
  - `live`: `KeypointHeatmapUNet3D`, `kabsch_align_so3`, `pose_refiner.refine_pose_on_mri`, `NeedleTrajectoryNet` V4 (`_fit_cantilever_deflection`, `sample_needle_trajectory_torch`, `tip_head_1d` con `feat_c + 4`).
  - `leftover`: `SimpleResNet3DBackbone`, `head_rot6d_delta` (compatibilidad `state_dict`), `needle_model_v2_cnn.pth` (incompatible con `844b80e+`).
  - `ghost`: `proto_bank`, `rbf_dtip`, `rbf_len`, `nearest_5`, `best_needle_model_augmented.pth` (`head.5.weight == 0`).

## Gaps
- `MANUAL_TECNICO.md` (§3.5) define `F(u) = 0.5*(u*sqrt(1+u^2)+arcsinh(u))` y divide por `4*a2`; el código real `needle_models.py` divide por `2.0 * a2_exp` (gana el código; ver [claims/metricas-y-formulas.md](../claims/metricas-y-formulas.md)).
