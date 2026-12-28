---
type: source
description: Especificación matemática de incertidumbre de inserción, regularización Ridge, inversión analítica de arco, PVE y fusión MAP.
tags: [live, fisica, agujas]
status: verified (commit d1f7d71)
---

# Fuente: NEEDLE_UNCERTAINTY_AND_KINEMATICS.md

- **Archivo raw:** `sources/raw/NEEDLE_UNCERTAINTY_AND_KINEMATICS.md` (alias `incertidumbre`).
- **Universo:** `live` (con nota de actualización 2026-12-26: `sigma_tool_default = 2.5 mm`).

## Gaps
- Las cifras iniciales de la sección 1 (`-5.34 mm`, `sigma_tool = 5.17 mm`) pertenecen a la cohorte previa de 4 casos; la estadística limpia vigente de 14 RM / 84 agujas está en el bloque `IMPORTANT` actualizado y en `modelos`.
- La sección 12 describe FiLM + *dummies* para backbones anteriores; en `heatmap_kabsch` la orientación ya no depende de `head_rot6d_delta`.
