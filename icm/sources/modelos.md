---
type: source
description: Informe principal auditado (2026-12-26) de UtrechtTool con métricas reales sin fuga, cascada CPU y hoja de ruta clínica.
tags: [live, auditoria, arquitectura]
status: verified (commit d1f7d71)
---

# Fuente: MODELOS_IA_Y_HOJA_RUTA_CLINICA.md

- **Archivo raw:** `sources/raw/MODELOS_IA_Y_HOJA_RUTA_CLINICA.md` (alias `modelos`).
- **Universo:** `live` (documento rector vigente).
- **Respaldo de:** arquitectura en dos etapas, auditoría de fuga (14 RM únicas / 84 agujas), 5-fold CV Etapa 1 y Etapa 2, cascada en vivo con `pose_refiner.py`.

## Gaps
- La sección 4.4 indica que la integración GUI de `pose_refiner.py` estaba pendiente, pero los commits `f7943cb` y `d1f7d71` ya la añadieron a `UtrechtTool.py`.
- No incluye los arrays crudos por aguja (`temp/Monai_iu_v2/cases/` no está presente en este nodo).

## What stays out
- Identificadores largos de carpetas de casos de validación (sustituidos en diapositivas por `Val-A (145602)` y `Val-B (132303)`).
