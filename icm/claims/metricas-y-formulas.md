---
type: claim
description: Verificación de cifras clave, fórmulas y discrepancias código-vs-documentación antes de publicar diapositivas o animaciones.
---

# Afirmaciones numéricas y fórmulas verificadas (`UtrechtTool`, commit `d1f7d71`)

Verificado: 2026-12-27 contra `sources/raw/` y comprobación NumPy determinista en `mock_data/UtrechtTool/`.

Status words: **verified** · **speaker's account** · **not checked** · **needs the speaker**.

## 1. Denominador de la primitiva analítica de longitud de arco

- "(_arc_primitive_torch(u) - F0) / (2.0 * a2_exp)" (needle_py §1)

Leans on: [voladizo-e-inversion-arco](../concepts/voladizo-e-inversion-arco.md).
Checked: 2026-12-27 comparando `sources/raw/MANUAL_TECNICO.md` (§3.5, que escribe `F(u) / (4 a_2)` teniendo ya `0.5` dentro de `F`) frente a `sources/raw/needle_models.py` (`(F(u) - F0) / (2.0 * a2_exp)`) y derivación exacta (`du = 2 a_2 dz`).
Status: **verified** (gana el código: `2 a_2` con `F(u) = 0.5*(u*sqrt(1+u^2)+arcsinh(u))`).
Safe version: `L(z_end) = F(2 a_2 z_end) / (2 a_2)` cuando `a_1 = 0`.

## 2. Brazo de palanca y valores singulares de los 6 puntos clave

- "los 6 puntos clave abarcan" (modelos §2.1)

Leans on: [palanca-y-cuasi-planaridad](../concepts/palanca-y-cuasi-planaridad.md).
Checked: 2026-12-27 con NumPy sobre `CANONICAL_KPS_SPT_MM` y `PIVOT_LOCAL_SPT_MM` en `sources/raw/models.py`: rango `[66.0, 9.0, 21.8] mm`, valores singulares `[55.754, 20.824, 0.988] mm`, brazo de palanca `176.39 mm`, `d_piv(5.95°) = 18.31 mm`, `d_piv(0.33°) = 1.02 mm`.
Status: **verified**.
Safe version: `SV = [55,8; 20,8; 0,99] mm`, `s₃/s₁ = 0,018`, brazo de palanca `176,4 mm`.

## 3. Métricas reales Etapa 1 + Refinador + Etapa 2 V4 (5-fold CV)

- "V4` (`844b80e`, `i_ctr@32² + dI/dz + prior`, `σ_tool=2.5`)" (modelos §4.3)

Leans on: [auditoria-sin-fuga](../concepts/auditoria-sin-fuga.md), [refinador-local-lumenes](../concepts/refinador-local-lumenes.md).
Checked: 2026-12-27 contrastando `sources/raw/MODELOS_IA_Y_HOJA_RUTA_CLINICA.md` con `mock_data/UtrechtTool/metricas_auditadas.json`:
- Etapa 1 (`ep80`, 14 casos): rotación mediana `6,13° → 1,73°`, pivote `17,15 → 3,14 mm`.
- Refinador (14 casos perturbados): rotación mediana `5,97° → 0,35°`, punta IU `6,18 → 0,88 mm`, `0` falsos positivos (`1` rechazo por contraste débil).
- Cascada `Val-A (145602)`: rotación `5,95° → 0,33°`, pivote `17,01 → 1,30 mm`, punta agujas V4 `3,96 → 1,98 mm`, MTRE `2,58 → 1,39 mm`.
- Cascada `Val-B (132303)`: rotación `6,69° → 0,40°`, pivote `17,19 → 1,25 mm`, punta agujas V4 `5,91 → 3,63 mm`, MTRE `4,42 → 1,93 mm`.
- Etapa 2 5-fold CV (84 agujas): `Baseline L_nom` `20,2%` (`3,69 mm`) · `V2` `33,3%` (`3,41 mm`) · `V3` `29,8%` (`3,94 mm`) · `V4` `34,5%` (`3,32 mm`, `+14,3 pp`).
- Fold 3 de `V4`: `tip = 6,19 mm`, `mtre = 2,84 mm` (frente a `2,25–3,17 mm` en Folds 1, 2, 4, 5).
Status: **verified**.
Safe version: usar exactamente los valores de `mock_data/UtrechtTool/metricas_auditadas.json`.

## 4. Cota física PVE por anisotropía de vóxel

- "Para un corte de" (incertidumbre §11.3)

Leans on: [fusion-bayesiana-pve](../concepts/fusion-bayesiana-pve.md).
Checked: 2026-12-27 con NumPy: `sx = sy = 0.3125 mm`, `sz = 2.70 mm`, inclinación `20°` → `sigma_L_slice = 2.539 mm`, `sigma_PVE = 2.539 / sqrt(12) = 0.733 mm` (`0.779 mm` axial puro).
Status: **verified**.
Safe version: `σ_PVE = 0,73 mm` (20°) / `0,78 mm` (axial puro).
