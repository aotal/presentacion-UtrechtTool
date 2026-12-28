# Modelos de IA de UtrechtTool y Hoja de Ruta para Implantación Clínica Experimental

> **Versión:** 2026-12-26 (rama `NewNeedleReconstruction`, commit de referencia de código `844b80e`)  
> **Audiencia:** Radiofísicos hospitalarios, oncólogos radioterápicos e ingenieros de IA/imagen médica responsables de explicar, auditar, desplegar experimentalmente o escalar el sistema a más casos y aplicadores modernos (Geneva, Venezia, etc.).

Este documento consolida de forma transparente y verificada la arquitectura actual de **UtrechtTool** (Etapa 1 intracavitaria + Etapa 2 intersticial), la auditoría de datos realizada tras detectar fuga de información (*data leakage*) y memorización de prototipos en los modelos de noviembre de 2026, los resultados reales sin fuga en validación cruzada estricta de 5 pliegues (*5-fold patient-level CV*) y pruebas en vivo en **3D Slicer (CPU local)**, el protocolo de implantación clínica experimental (*human-in-the-loop*), y la hoja de ruta técnica para entrenar con cohortes mayores y migrar a aplicadores modernos.

---

## 1. Visión General: Arquitectura Desacoplada en Dos Etapas

El problema geométrico de la braquiterapia ginecológica IC/IS guiada por RM T2 se desacopla en **dos redes neuronales compactas e independientes** combinadas con **operadores matemáticos analíticos exactos** (libres de pesos aprendibles):

```mermaid
flowchart LR
    subgraph Entrada ["Entrada local en estación clínica (0 PHI fuera del equipo)"]
        MRI["Volumen RM T2<br/>(NIfTI / DICOM)"]
        Meta["Metadatos clínicos<br/>L_nom, espesor corte, dummies"]
    end

    subgraph Etapa1 ["Etapa 1: Pose Intracavitaria (ApplicatorPoseRiemannianNet)"]
        Unet["KeypointHeatmapUNet3D<br/>(4 canales físicos equivariantes,<br/>sin CoordConv absoluto)"]
        DSNT["DSNT Spatial Soft-Argmax 3D<br/>6 puntos clave físicos (KP0–KP5)"]
        Kabsch["Kabsch SVD uniforme analítico<br/>R ∈ SO(3) (det=+1) + pivote SE(3)"]
        Hinges["Cabezas auxiliares<br/>Bisagras SO(2), IU, dummies"]
    end

    subgraph Revision ["Puerta Humana Obligatoria"]
        QA1["Revisión / micro-ajuste 3D Slicer<br/>(O1, O2, IU, Soporte)<br/>Conectores SE(3) validados"]
    end

    subgraph Etapa2 ["Etapa 2: Agujas Intersticiales (NeedleTrajectoryNet V4)"]
        Crop["Recortes cilíndricos 32×32×32<br/>alineados a cada conector SE(3)"]
        CNN["CNN 3D anisotrópica<br/>(solo canal RM, GroupNorm + GELU)"]
        SA2D["SpatialSoftArgmax2D<br/>línea central sub-píxel por corte"]
        Cant["Ajuste parabólico en voladizo<br/>a1=0, equivariante en φ"]
        Tip1D["Cabeza 1D de punta (68 canales)<br/>feat + i_ctr@32² + contraste + dI/dz + prior"]
        MAP["Fusión Bayesiana MAP<br/>σ_tool=2.5 mm + cota PVE (s_z/√12)"]
    end

    subgraph Salida ["Salida verificada"]
        Slicer["Curvas, mallas 3D y QA semafórico<br/>*_utrecht_session.json + RTPLAN"]
    end

    MRI --> Unet --> DSNT --> Kabsch --> QA1
    Unet --> Hinges --> QA1
    QA1 --> Crop
    MRI --> Crop
    Meta --> Tip1D
    Meta --> MAP
    Crop --> CNN --> SA2D --> Cant --> Slicer
    CNN --> Tip1D --> MAP --> Slicer
    SA2D --> Tip1D
```

### ¿Por qué este diseño desacoplado es adecuado para uso clínico?
1. **Separación de escalas espaciales**: El soporte rígido, los ovoides y el tándem ocupan decenas de centímetros; las agujas ProGuide tienen $\sim 1.6\text{ mm}$ de diámetro ($<0.01\%$ del volumen). Separar ambas etapas evita que el gradiente intracavitario ahogue a las agujas.
2. **Privacidad y soberanía del dato (RGPD / PHI)**: **El 100% de la inferencia ocurre localmente en CPU** en la estación del usuario (`1.40–3.57 s` para Etapa 1; `0.84 s` para Etapa 2 con 6 agujas en portátil estándar). Ninguna imagen RM sale del hospital durante la reconstrucción clínica.
3. **Control humano intermedio**: La Etapa 1 **no genera automáticamente el plan final ni las agujas**; exige que el especialista valide o refine la pose intracavitaria antes de lanzar la Etapa 2 sobre los conectores verificados.
4. **Robustez ante escasez de datos**: Al sustituir memorización de plantillas (`proto_bank`) por operadores geométricos y físicos exactos (Kabsch SVD, ajuste en voladizo, inversión de arco y fusión bayesiana MAP), las redes aprenden señales visuales reales de la RM en lugar de memorizar casos de entrenamiento.

---

## 2. Qué se Entrena vs. Qué es Analítico

Los conteos exactos de parámetros han sido medidos directamente sobre PyTorch en el código del commit `844b80e`:

### 2.1 Etapa 1 — `ApplicatorPoseRiemannianNet` (`backbone_type="heatmap_kabsch"`)
- **Total de parámetros:** **`2,875,529`** (`100%` entrenables en el objeto; nota: `head_rot6d_delta` se mantiene instanciada por compatibilidad de `state_dict`, aunque el `forward` usa Kabsch SVD analítico).
  - `backbone` (`KeypointHeatmapUNet3D`): `2,682,486`
  - `local_feat_proj`: `54,528`
  - `head_rot6d_delta`: `36,230` *(conservada solo para compatibilidad/diagnóstico; sustituida en `forward` desde `e08cb2d`)*
  - `head_hinges` ($\theta_1, \theta_2 \in \text{SO}(2)^2$): `33,410`
  - `head_iu_kinematics`: `17,923`
  - `head_centroid_residual`: `16,771`
  - `head_tips`: `16,643`
  - `head_dummy`: `16,513`
  - `film_gamma` + `film_beta`: `512 + 512 = 1,024`
- **Entradas equivariantes** (`KeypointHeatmapUNet3D.extract_equivariant_channels`): 4 canales locales derivados exclusivamente de la intensidad RM (**sin CoordConv absoluto**, para generalizar ante traslaciones pélvicas grandes): `[mri, dark, bright, grad]`.
- **6 puntos clave físicos (`CANONICAL_KPS_SPT_MM`)** situados dentro del campo de visión (FOV) de la RM:
  - `KP0`/`KP1`: centros físicos de ovoides derecho (`OV1`) e izquierdo (`OV2`).
  - `KP2`/`KP3`: tallos colpostatos (24 mm caudal).
  - `KP4`/`KP5`: base cervical y tramo uterino medio del tándem IU.
- **Operadores analíticos (0 parámetros):**
  - **DSNT (`Spatial Soft-Argmax 3D`)**: coordenadas continuas sub-vóxel de cada punto clave.
  - **Kabsch SVD uniforme en `float32` (`kabsch_align_so3`, commit `e08cb2d`)**: obtiene $R \in \text{SO}(3)$ con guardia de reflexión ($\det R = +1$) directamente desde los 6 puntos predichos, eliminando el sesgo hacia `R_fallback` de la rama `head_rot6d_delta`. El ponderado aprendido `kabsch_weights` fue descartado porque el Kabsch uniforme lo superó (`2.58° / 4.67 mm` vs. `2.68° / 5.19 mm`).
  - **Anclaje intracavitario del pivote**: traslada la pose desde el centroide local de los 6 puntos clave al pivote externo (~`172–174.5 mm` de brazo de palanca).
  - **Limitación geométrica actual**: los 6 puntos clave abarcan `[66.0, 9.0, 21.8] mm` con valores singulares **`[55.75, 20.82, 0.99] mm`**. Al ser casi planares (3.er valor singular muy débil), pequeñas imprecisiones fuera del plano en los keypoints se amplifican en rotación alrededor del eje longitudinal y en el pivote externo.

### 2.2 Etapa 2 — `NeedleTrajectoryNet` V4 (`bc79bd8` + `844b80e`)
- **Total de parámetros:** **`202,214`** (`100%` entrenables).
  - `stem` (convoluciones anisotrópicas `(3,3,1)`, solo **canal 0 RM**): `9,632`
  - `layer1`: `55,424`
  - `layer2` (dilatación axial `(1,1,2)`): `110,720`
  - `soft_argmax` (`SpatialSoftArgmax2D`, mapa `16×16`): `66`
  - `tip_head_1d` (`Conv1d`, entrada **`feat_c + 4 = 68` canales**): `24,193`
  - `beta_head` (solo activa si `enforce_tangency=False`): `2,177`
  - Escalares aprendibles: `log_s_scale` (`1`), `tip_temp` (`1`).
- **Buffers fijos (0 parámetros):** `z_grid (32,)`, `soft_argmax.grid_x (16, 16)`, `soft_argmax.grid_y (16, 16)`.
- **Operadores analíticos y mejoras clave respecto a la versión de noviembre:**
  1. **Eliminación total de memorización y heurísticas**: se eliminaron `proto_bank`, `rbf_dtip`, `rbf_len`, el redondeo `nearest_5` y las cajas asimétricas codificadas a mano (`dx_O1 in [-2.5,-1.5]`).
  2. **Aumentación exacta de *roll* axial de 360°** (`apply_random_axial_roll_torch`): rota cada recorte y su *ground truth* alrededor de $Z'$, manteniendo intacto el canal longitudinal de *prior* `L_tool`.
  3. **Supervisión en el marco local del conector muestreado**: resuelve el conflicto previo entre `perturb_connectors` y `gt_poly2` y añade supervisión densa por corte sobre la línea central y la distribución 1D de la punta en $z$.
  4. **Ajuste parabólico en voladizo (`_fit_cantilever_deflection`)**: $x'(z) = c_x z^2, \; y'(z) = c_y z^2$ ponderado por confianza, exactamente equivariante en el ángulo acimutal $\phi$ y con tangencia estricta ($a_1 = 0$) en la salida del ovoide.
  5. **Cabeza 1D de punta híbrida V4 (`844b80e`)**: combina las características 3D atendidas `feat_prof` (64 canales) con 4 señales físicas explícitas a resolución completa `32×32`:
     - `i_ctr`: intensidad media en el centro del catéter (interpolada trilinealmente a `32×32`).
     - `i_contrast = i_mean - i_ctr`: contraste positivo donde el vacío de señal del plástico es oscuro.
     - `di_dz`: derivada axial central (pico positivo en la transición vacío oscuro $\to$ tejido).
     - `prior_prof`: perfil sigmoide enmascarado de la lectura nominal de regla `L_tool`.
  6. **Fusión Bayesiana MAP con cota física PVE**:
     $$\hat{L}_{\text{MAP}} = \frac{\frac{1}{\sigma_{\text{tool}}^2} L_{\text{tool}} + \frac{1}{\sigma_{\text{net,eff}}^2} L_{\text{vis}}}{\frac{1}{\sigma_{\text{tool}}^2} + \frac{1}{\sigma_{\text{net,eff}}^2}}, \qquad \sigma_{\text{net,eff}}^2 = \max\!\left(\sigma_{\text{net}}^2,\; \frac{s_z^2}{12}\right)$$
     con valor por defecto $\sigma_{\text{tool}} = 2.5\text{ mm}$ (V4; antes `5.17 mm`), cableado desde el selector de la interfaz de 3D Slicer junto con `slice_thickness_mm`.
  7. **Decodificador analítico de longitud de arco** (`sample_needle_trajectory_torch`): reconstruye los 20 puntos de control 3D respetando la longitud de arco real $\hat{L}_{\text{MAP}}$.

---

## 3. Convención de Coordenadas (Origen de Errores Históricos)

Para evitar desfases silenciosos de 180° o traslaciones erróneas al integrar nuevos visores o modelos:

1. `UtrechtTool/dataset_exporter.py` guarda el centro de imagen `ImgCenter` en espacio **LPS** (DICOM).
2. `convert_targets_lps_to_ras()` convierte los targets al marco **`RAS_centered`**:
   $$\vec{p}_{\text{RAS\_centered}} = \operatorname{diag}(-1, -1, 1)\,\left(\vec{p}_{\text{RAS}} - \vec{c}_{\text{RAS}}\right)$$
3. `training/predict.py` debe invocarse como módulo (`python -m training.predict`) y devuelve poses en `RAS_centered`, etiquetadas explícitamente desde `e08cb2d` con:
   - `"coordinate_frame": "RAS_centered"`
   - `"rotation_source": "kabsch_svd"`
4. `UtrechtTool/UtrechtTool.py` suma `center_ras` para recuperar las coordenadas de mundo **RAS** de 3D Slicer.

> **Nota sobre verificación visual en Slicer:** para superponer mallas de referencia con predicciones en mundo RAS se debe hornear (*bake*) primero `GetMatrixTransformToWorld()` del nodo *parent* antes de aplicar `T_delta`. En el corte sagital `Green` de Slicer, el *offset* sigue el eje `+L` (`-R`), por lo que para centrar en `R = +x` hay que fijar `offset = -x`.

---

## 4. Auditoría de Datos y Resultados Reales Verificados (Sin Fuga)

### 4.1 Hallazgos críticos de la auditoría (2026-12-26)
- **Duplicado exacto en el dataset original**: de 15 carpetas, solo hay **14 RM únicas** (`IU6CurvaO20N40` y `case_IU4RectaO25N30_1_20180312_120855` son idénticas byte a byte: `23,205,711` bytes, MD5 `c3b081efc1a2e0b0fbcb3995e8c37751`).
- **Caso mal etiquetado corregido**: `IUCurvaO20N30` estaba etiquetado como sonda `189745-06` ($\varnothing 6\text{ mm}, 30^\circ$; `clamp = 44.86 mm`, `rawRMSE = 44.93 mm`, ratio señal RM `0.89`). La pieza física real era **`110298-06`** ($\varnothing 4\text{ mm}, 30^\circ$); tras revalidar: `clamp = 2.78e-15 mm`, `rawRMSE = 0.68 mm`, ratio RM `2.77`, error pico `0.79 mm`.
- **Por qué se invalidaron las métricas de noviembre de 2026**:
  - Los antiguos `MTRE = 1.31 mm` (Etapa 1) y `72.2%–94.4%` (Etapa 2) estaban inflados por **fuga de datos (*data leakage*)** y por **memorización mediante `proto_bank`**.
  - En el antiguo `best_needle_model_augmented.pth`, la auditoría de pesos demostró que la CNN 3D **nunca recibió aprendizaje efectivo** (`head.5.weight max == 0.000000`, `proto = 96/96`); dependía de cajas geométricas asimétricas hardcodeadas y redondeo `nearest_5`.
- **Estadísticas limpias de las 84 agujas activas** (14 casos únicos, `temp/Monai_iu_v2/cases/`):
  - `0` anomalías de conectores/puntos; `a1 = 0.00` en las 84.
  - $L_{\text{nom}}$: `33.57 ± 3.50 mm` (rango `30–40 mm`).
  - $L_{\text{fit}}$: `32.61 ± 5.34 mm` (rango `16.32–41.73 mm`).
  - $\Delta L = L_{\text{fit}} - L_{\text{nom}}$: `-0.96 ± 3.14 mm` (mediana `-0.04 mm`, mín `-13.68 mm`, máx `+2.28 mm`).
  - Deflexión en punta (`defl_mm`): `2.56 ± 1.50 mm` (mediana `2.34 mm`, máx `6.70 mm`).
  - Contraste oscuro verificable en **`95.2%` (`80/84`)** de los recortes (`ring - ctr = +0.0873`, `img_mean - gt = +0.1519`).
  - Dos casos concentran las retracciones severas: **`IUCurvaO20N30`** ($\Delta L = [-2.3, -7.1, -13.7, -4.8, -6.9, -8.2]\text{ mm}$) y **`IU6RectaO20N30`** ($\Delta L = [+0.9, -1.7, -0.7, -10.8, -10.7, -12.5]\text{ mm}$).

### 4.2 Etapa 1 (Intracavitaria): Impacto de Kabsch SVD y pruebas en vivo en 3D Slicer

El antiguo `best_applicator_model_heatmap_kabsch.pth` guardó la **época 5** por ruido temprano de validación (`val_mtre_mm = 15.07 mm`). El checkpoint activo es **`latest_applicator_model_heatmap_kabsch_ep80.pth` (época 80)**, que sobre los 14 casos logra error de centroide de keypoints de mediana `0.58 mm` (media `0.90 mm`) y error medio de keypoints de mediana `0.91 mm` (media `1.35 mm`).

| Evaluación Etapa 1 (`ep80`) | Rotación (`head_rot6d_delta`) | **Rotación (`kabsch_svd`, `e08cb2d`)** | Pivote (`head_rot6d_delta`) | **Pivote (`kabsch_svd`, `e08cb2d`)** |
| :--- | :---: | :---: | :---: | :---: |
| **14 casos (12 train + 2 val) — Media** | `6.60°` | **`2.58°`** | `17.09 mm` | **`4.85 mm`** |
| **14 casos (12 train + 2 val) — Mediana** | `6.13°` | **`1.73°`** | `17.15 mm` | **`3.14 mm`** |
| **14 casos (12 train + 2 val) — Máximo** | `13.72°` | **`6.69°`** | `38.69 mm` | **`17.19 mm`** |

**Pruebas en vivo en 3D Slicer (CPU portátil, vértices horneados en mundo RAS):**

| Caso clínico | Split | Tiempo CPU | Rotación | Pivote | O1 | O2 | IU | Soporte |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `IUCurvaO20N30` (`110298-06`, $\varnothing 4\text{ mm}, 30^\circ$) | Train (revalidado) | `3.57 s` | `1.94°` | `3.22 mm` | `0.83 mm` | `1.17 mm` | `2.37 mm` | `3.29 mm` |
| `IU6RectaO20N30` ($\varnothing 6\text{ mm}, 15^\circ$) | Train | `2.29 s` | `1.37°` | `4.23 mm` | `0.96 mm` | `0.68 mm` | `3.94 mm` | `4.25 mm` |
| `case_patient_20261105_145602` ($\varnothing 4\text{ mm}, 15^\circ$) | **Val no visto** | `1.40 s` | `5.95°` *(antes `9.69°`)* | `17.01 mm` *(antes `27.16 mm`)* | `1.70 mm` | `1.57 mm` | `12.93 mm` | `17.18 mm` |

**Interpretación honesta:** con solo 12 casos de entrenamiento, la Etapa 1 ya sitúa los ovoides con error de `1.57–1.70 mm` en un caso **no visto**, pero la rotación (`5.95°`) y el brazo de palanca de `~172 mm` amplifican el error en la punta IU y el soporte externo. En el estado actual debe presentarse como un ***warm-start* rápido para refinamiento de un clic**, no como sustituto autónomo de la revisión médica.

### 4.3 Etapa 2 (Intersticial): Validación cruzada estricta 5-fold OOF (`14` casos, `84` agujas)

Ejecutada con `tools/eval_needles_5fold.py` (60 épocas/pliegue, separación estricta por paciente, sin fuga):

| Modelo / Variante | Error Punta (media / med) | MTRE Trayectoria (media / med) | `\|L_map\|` | `\|L_vis\|` | Éxito clínico (`tip<2 mm` y `mtre<1.5 mm`) | Estado |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline recta `L_nom` (sin IA)** | `3.69 / 2.91 mm` | `1.51 / 1.16 mm` | `1.87 mm` | — | `20.2%` | Referencia |
| **V2** (`bc79bd8`, `avg_pool 16²`, `σ_tool=5.17`) | `3.41 / 2.71 mm` | `1.45 / 1.08 mm` | `2.01 mm` | `2.52 mm` | `33.3%` | Superada |
| **V3** (cabeza visual pura, sin `prior_prof`) | `3.94 / 2.87 mm` | `1.75 / 1.16 mm` | `2.81 mm` | `5.76 mm` | `29.8%` | **Descartada** (alta varianza con 11 train) |
| **V4** (`844b80e`, `i_ctr@32² + dI/dz + prior`, `σ_tool=2.5`) | **`3.32 / 2.48 mm`** | **`1.39 / 1.05 mm`** | **`1.90 mm`** | **`2.35 mm`** | **`34.5%`** *(+14.3 pp vs. recta)* | **Activa (supera a V2 en los 5 folds)** |
| *Cota oráculo recta `L_fit` (solo deflexión)* | *`2.56 / 2.41 mm`* | *`0.88 / 0.83 mm`* | *`0.00 mm`* | *—* | *—* | *Límite teórico sin curvatura* |

**Desglose por pliegue (V4):**
- **Fold 1:** `tip = 2.25 mm`, `mtre = 0.91 mm`, `|L_map| = 1.17 mm`
- **Fold 2:** `tip = 2.51 mm`, `mtre = 1.00 mm`, `|L_map| = 1.16 mm`
- **Fold 3** *(concentra ambos casos de retracción severa)*: `tip = 6.19 mm`, `mtre = 2.84 mm`, `|L_map| = 4.85 mm`
- **Fold 4:** `tip = 2.40 mm`, `mtre = 0.95 mm`, `|L_map| = 1.10 mm`
- **Fold 5:** `tip = 3.17 mm`, `mtre = 1.19 mm`, `|L_map| = 0.84 mm`

**Prueba en vivo en 3D Slicer (CPU portátil, `needle_model_v2_cnn.pth`, `0.84 s` para 6 agujas):** en el caso no visto `case_patient_20261105_145602`, la distancia media `pred → malla GT` en las 5 agujas completas fue `NEEDLE1R = 0.82 mm`, `2R = 0.83 mm`, `3R = 0.65 mm`, `2L = 1.07 mm`, `3L = 0.69 mm` (`NEEDLE1L` solo tenía 1 fiducial en la sesión antigua). Sobre el `.npz` completo en `raptor`, el mismo holdout obtuvo `tip = 1.61 mm`, `mtre = 0.60 mm`, `|L_map| = 0.48 mm`.

> **Conclusión clave para el comité clínico:** fuera del Fold 3 (retracciones severas de `−10` a `−14 mm`, subrepresentadas en los 14 casos), V4 ya opera en el rango de **`~2.2–3.2 mm` de punta y `~0.9–1.2 mm` de MTRE** sin ninguna fuga de datos. El principal cuello de botella actual es **el tamaño y la diversidad de la cohorte**, no la arquitectura.

### 4.4 Actualización posterior (2026-12-26): Ablación `kps6` vs `kps10_3d` y Refinador Geométrico Local (`pose_refiner.py`)

**A. Ablación `5-fold CV` estricta de Etapa 1 (`14` RM únicas, `80` ép./pliegue, `warmup_best = 20`):**

| Configuración | Ángulo OOF (`FINAL` / `BEST`) | Pivote OOF (`FINAL` / `BEST`) | `ic6` TRE OOF (`FINAL` / `BEST`) | Decisión |
| :--- | :---: | :---: | :---: | :--- |
| Pre-`e08cb2d` (`head_rot6d_delta`, 6 kps) | `8.64°` / `7.69°` | `22.99 mm` / `18.99 mm` | `6.29 mm` (med `5.78`) | Superada |
| **`kps6_kabsch_e08cb2d`** (6 kps en lumen, `Kabsch SVD`) | **`8.22°` (`7.07°`) / `7.68°` (`6.70°`)** | **`19.79 mm` / `18.20 mm`** | `6.10 mm` (med `4.88`) / `5.58 mm` | **Mantener como *warm-start*** |
| `kps10_3d_kabsch` (10 kps con caras AP ±10 mm, `SV3 = 19.83 mm`) | `8.95°` (`7.78°`) / `8.61°` (`6.94°`) | `23.37 mm` / `22.13 mm` | **`5.84 mm` (med `4.91`) / `5.44 mm`** | Descartada (caras AP en tejido sin contraste) |

**B. Refinamiento geométrico local determinista ([`UtrechtTool/pose_refiner.py`](../UtrechtTool/pose_refiner.py)):**
- Algoritmo *Iterative Trimmed Perpendicular-Peak Kabsch SVD* (`0` parámetros entrenables, `~0.20 s` en CPU, puerta de seguridad `min_final_contrast = 0.25`; tests `3/3 OK` en `tests/test_pose_refiner.py`).
- Sobre los **14 casos reales** con perturbación inicial tipo Etapa 1 (`4.5–8.0°` + `~3.5 mm`): rotación mediana `5.97° → 0.35°`, punta IU mediana `6.18 mm → 0.88 mm`, `0` falsos positivos (`081111` rechazado limpiamente por brillo dummy débil).
- **Cascada real `Stage 1 (ep80) → pose_refiner → Stage 2 V4` en CPU sobre ambos casos *val no vistos*:**
  - `132303` (`S1 0.60 s + Refiner 0.20 s`): rotación `6.69° → 0.40°`, pivote `17.19 → 1.25 mm`, punta IU `9.29 → 0.80 mm`, `IC mean 3.06 → 0.77 mm`; agujas V4: punta **`5.91 → 3.63 mm`**, MTRE **`4.42 → 1.93 mm`**.
  - `145602` (`S1 0.45 s + Refiner 0.16 s`): rotación `5.95° → 0.33°`, pivote `17.01 → 1.30 mm`, punta IU `5.23 → 1.11 mm`, `IC mean 2.62 → 1.15 mm`; agujas V4: punta **`3.96 → 1.98 mm`**, MTRE **`2.58 → 1.39 mm`**.
  *(Pendiente de integrar en un botón / checkbox de la interfaz gráfica de `UtrechtTool.py`.)*

---

## 5. Checkpoints Activos y Compatibilidad

| Archivo en `models/` | Tamaño | SHA-256 | Estado y Compatibilidad |
| :--- | :---: | :--- | :--- |
| **`latest_applicator_model_heatmap_kabsch_ep80.pth`** | `36,880,097 B` | `1d0189552fc6a5528ebef9995049ca4f79fec90231191996bc01c5fd417cb337` | **ACTIVO (Etapa 1).** Requiere código `e08cb2d+` (`heatmap_kabsch` + Kabsch SVD). |
| **`needle_model_v4_cnn.pth`** | `820,016 B` | `89219221567272da421117536c2ebefc2fe42cae0fecf5e998c452c86fac8a99` | **ACTIVO (Etapa 2).** Entrenado en los 14 casos únicos (60 épocas). Requiere código `844b80e+` (`tip_head_1d` con `feat_c + 4`). |
| `needle_model_v2_cnn.pth` | `819,056 B` | `3d083992315126a6ff559507351c75cd55757524a10590f2ab55db9d38e3bffb` | **Anterior (holdout `145602`).** **Incompatible** con `844b80e+` (`feat_c + 3` vs `feat_c + 4`). |
| `applicator_model*.pth` / `best_applicator_model_augmented.pth` | `7.03 MB` | `80e8ae40…` / `563029c3…` | **Obsoletos e incompatibles** con `e766efc+` (`state_dict` distinto; antiguo `proto_bank`). |
| `needle_model*.pth` / `best_needle_model_augmented.pth` | `798 KB` | `1c3a15a8…` / `fcd4bdad…` | **Obsoletos** (noviembre 2026: CNN 3D sin entrenar efectiva, `head.5.weight == 0`). |

> [!TIP]
> **Autodescubrimiento actualizado en `UtrechtTool.py`:** El panel de inferencia IA prioriza automáticamente `latest_applicator_model_heatmap_kabsch_ep80.pth` y `needle_model_v4_cnn.pth` (y ya **no** hace *fallback* silencioso a los pesos incompatibles `*_augmented.pth` ni `v2`). Si el campo aparece vacío tras actualizar el repo, copie los checkpoints en `models/` desde PowerShell/terminal externa (nunca dentro del hilo Qt de Slicer) y verifique el SHA-256.

---

## 6. Protocolo Propuesto de Implantación Clínica Experimental (*Shadow Mode* / Asistida)

Para integrar UtrechtTool experimentalmente en un flujo clínico real sin comprometer la seguridad de la paciente ni la privacidad:

1. **Modalidad asistida (*human-in-the-loop*), nunca autónoma**:
   - La IA actúa exclusivamente como **inicializador rápido (*warm-start*)** bajo supervisión de radiofísico/oncólogo radioterápico.
2. **Privacidad y cumplimiento RGPD / DICOM PS 3.15 Anexo E**:
   - Ejecutar inferencia **100% local en CPU** en la estación clínica.
   - Si se exportan casos para investigación o reentrenamiento en servidor GPU remoto (`raptor`), anonimizar previamente con auditoría de metadatos PHI (`PatientName`, `PatientID`, fechas, UIDs) antes de abandonar la red hospitalaria.
3. **Flujo paso a paso en cada paciente experimental**:
   1. Cargar RM T2 en 3D Slicer; configurar sonda IU, diámetros de ovoides, `slice_thickness_mm` y presencia de dummies.
   2. Ejecutar **Etapa 1** (`latest_applicator_model_heatmap_kabsch_ep80.pth`). Verificar alineación en cortes Axial/Sagital/Coronal y en 3D. **Refinar manualmente** con *sliders* / botón `Calculate` hasta encajar exactamente O1, O2, IU y soporte.
   3. Registrar la lista de agujas activas y la lectura de regla `L_nom` (con `σ_tool = 2.5 mm`, ajustable si hubo resistencia tisular conocida).
   4. Ejecutar **Etapa 2** (`needle_model_v4_cnn.pth`) **solo después** de validar los conectores de la Etapa 1.
   5. Revisar semáforo QA (`|ΔL|`, `R_min`, `RMSE`), inspeccionar puntas en cortes MPR alineados a cada aguja y ajustar manualmente cualquier aguja con posible retracción o baja señal.
   6. Guardar sesión completa `*_utrecht_session.json` para trazabilidad y auditoría comparativa (predicción IA vs. reconstrucción clínica final aprobada).
4. **Puertas de seguridad obligatorias antes de exportar `RTPLAN` a Oncentra**:
   - Confirmación visual en 3 planos de la sonda IU y de cada punta de aguja.
   - Verificación de ausencia de inversión 180° en tubos o cruces no físicos de catéteres.
   - Radio de curvatura $R_{\min} \ge 15\text{ mm}$ (óptimo $\ge 25\text{ mm}$).
   - Validación independiente por el radiofísico responsable conforme al protocolo del centro.
5. **Métricas a registrar prospectivamente en fase piloto**:
   - Tiempo total de reconstrucción (manual vs. asistida por IA).
   - Desplazamientos manuales aplicados tras el *warm-start* (Etapa 1 y Etapa 2).
   - Casos con retracción $>5\text{ mm}$ (objetivo prioritario de recolección).
   - Diferencias dosimétricas en TPS (`D90% CTV-HR`, `D2cc` vejiga/recto/sigma).

---

## 7. Hoja de Ruta: Más Casos y Aplicadores Modernos

### 7.1 Escalar el entrenamiento con más casos clínicos
Prioridades concretas derivadas de la auditoría actual:
1. **Higiene obligatoria de datos antes de cada entrenamiento**:
   - Deduplicación automática por **MD5/hash de vóxeles** y UID de estudio para evitar *data leakage*.
   - Separación estricta **por paciente** (*5-fold CV* reproducible con `tools/eval_needles_5fold.py` y equivalente para Etapa 1).
   - Ejecutar `tools/revalidate_iu_case.py` (corregido en `87ac6de` para sincronizar `TipIU` y `iu_slide_mm` en `*_utrecht_session.json`) para detectar sondas mal etiquetadas como ocurrió con `IUCurvaO20N30` (`189745-06` $\to$ `110298-06`).
2. **Mejoras de selección de checkpoint y geometría en Etapa 1**:
   - No guardar `best_model` en épocas tempranas ruidosas (p. ej. época 5): exigir periodo de calentamiento (*warmup*) o seleccionar por error medio/mediano de keypoints sobre pliegues de validación.
   - **Romper la cuasi-planaridad de `CANONICAL_KPS_SPT_MM`** (3.er valor singular `0.99 mm`): añadir puntos clave no coplanares visibles en RM (p. ej. puntos del cuerpo/cara anterior-posterior de ovoides y/o tramo distal de la curva IU con angulación conocida) para estabilizar rotación alrededor del eje longitudinal y reducir drásticamente el error en el pivote externo.
   - *(Hecho)* Autodescubrimiento de pesos actualizado en `UtrechtTool/UtrechtTool.py` para priorizar `heatmap_kabsch` y `needle_model_v4_cnn` sin *fallback* a checkpoints incompatibles.
3. **Mejoras en Etapa 2 (agujas)**:
   - Priorizar la incorporación de **casos con retracción tisular (`ΔL < -5 mm`)** para cerrar la brecha del Fold 3 (`tip = 6.19 mm` vs. `2.25–3.17 mm` en el resto de pliegues).
   - Reevaluar la ponderación de la cabeza 1D visual frente a `L_tool` cuando existan $\ge 40\text{–}60$ casos únicos (~`250–350` agujas).
   - Conservar siempre `needle_model_v4_cnn` en modo **evaluación de ablación controlada**: comparar contra baseline recta (`L_nom`) y contra oráculo `L_fit` en cada cohorte nueva.

### 7.2 Migración a aplicadores modernos (Geneva, Venezia, etc.)
El desacople entre geometría CAD de librería y visión local facilita enormemente añadir aplicadores modernos (véase también [`MIGRACION_NUEVO_APLICADOR.md`](MIGRACION_NUEVO_APLICADOR.md)):

| Componente | Qué requiere adaptación | Qué se reutiliza directamente |
| :--- | :--- | :--- |
| **Librería CAD y cinemática (`Resources/Data/`)** | Importar geometría Oncentra/CAD y matrices de conectores $4\times 4$ mediante `tools/config_builder/`; definir Grados de Libertad (p. ej. anillos/lunares en Venezia, separación variable en Geneva). | Motor `SE(3)` / `SO(3)`, exportación DICOM RTPLAN y formato `*_utrecht_session.json`. |
| **Etapa 1 (`ApplicatorPoseRiemannianNet`)** | Redefinir los **keypoints canónicos `CANONICAL_KPS_SPT_MM`** sobre estructuras visibles en RM **con mejor dispersión 3D** (evitando 3.er valor singular $<5\text{ mm}$). Evaluar cabeza unificada con `embedding(applicator_id)` + condicionamiento FiLM frente a pesos dedicados por familia. | `KeypointHeatmapUNet3D` equivariante (sin CoordConv absoluto), `DSNT`, `kabsch_align_so3` analítico y pipeline de aumentación. |
| **Etapa 2 (`NeedleTrajectoryNet` V4)** | Recalibrar `sigma_tool_default` y `enforce_tangency` si se usan agujas metálicas/rígidas en lugar de plástico ProGuide, o trayectorias oblicuas/cruzadas en anillos lunares (verificar ventana transversal `window_trans_mm = 24 mm` y `max_depth_mm = 50 mm`). | **Alta transferibilidad *zero-shot* / *few-shot***: opera en recortes cilíndricos canónicos locales centrados en cada conector `SE(3)`, por lo que la CNN 3D, `SpatialSoftArgmax2D`, el ajuste en voladizo y la fusión MAP se reutilizan sin rediseño. |
| **Validación previa al uso clínico** | Repetir `revalidate`, 5-fold CV por paciente, pruebas en vivo en Slicer CPU y validación dosimétrica en TPS (`D90% CTV-HR < 3%`, `D2cc OAR < 2%` / `< 0.5 Gy/fx`). | Scripts `tools/eval_needles_5fold.py` y suite de tests unitarios (`tests/`). |

---

## 8. Referencias Internas del Repositorio
- [`README.md`](../README.md) — Resumen general, instalación y uso rápido.
- [`CAPAS_ENTRENABLES_Y_COMPONENTES_ANALITICOS.md`](CAPAS_ENTRENABLES_Y_COMPONENTES_ANALITICOS.md) — Desglose de capas entrenables vs. operadores analíticos exactos.
- [`AUMENTACION_DATOS_Y_COMPARATIVA_MODELOS.md`](AUMENTACION_DATOS_Y_COMPARATIVA_MODELOS.md) — Aumentaciones implementadas y comparativa auditada (2026-12-26 vs. histórico).
- [`EVOLUCION_CRONOLOGICA_MODELO_Y_DATOS.md`](EVOLUCION_CRONOLOGICA_MODELO_Y_DATOS.md) — Historia completa incluyendo la **Fase 7 (2026-12-26)**.
- [`MANUAL_DE_INSTRUCCIONES.md`](MANUAL_DE_INSTRUCCIONES.md) — Operación clínica paso a paso en 3D Slicer.
- [`MANUAL_TECNICO.md`](MANUAL_TECNICO.md) — Fundamentos matemáticos en $\text{SE}(3)/\text{SO}(3)$ y bloque DICOM Oncentra.
- [`MIGRACION_NUEVO_APLICADOR.md`](MIGRACION_NUEVO_APLICADOR.md) — Guía de portabilidad a Geneva, Venezia y nuevos aplicadores.
