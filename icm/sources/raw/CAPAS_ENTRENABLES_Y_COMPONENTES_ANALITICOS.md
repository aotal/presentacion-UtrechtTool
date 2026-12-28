# Análisis de Capas Entrenables y Componentes Analíticos del Pipeline de Deep Learning

> [!IMPORTANT]
> **Actualización 2026-12-26 (commit `844b80e`):** Este documento ha sido actualizado para reflejar las arquitecturas activas sin `proto_bank`: **Etapa 1 `heatmap_kabsch`** (`KeypointHeatmapUNet3D` + DSNT + **Kabsch SVD analítico**, commit `e08cb2d`) y **Etapa 2 `NeedleTrajectoryNet` V4** (CNN 3D anisotrópica + `SpatialSoftArgmax2D` + ajuste en voladizo + `tip_head_1d` `feat_c + 4` + fusión MAP, commits `bc79bd8` y `844b80e`). Los conteos de parámetros de la Sección 1 fueron medidos directamente con PyTorch.

Este documento detalla qué capas de las redes convolucionales y cabezas densas se entrenan activamente mediante retropropagación de gradientes, qué módulos son operadores matemáticos analíticos en forma cerrada (libres de pesos), y la fundamentación teórica de la estrategia de entrenamiento de extremo a extremo (*end-to-end*) en **UtrechtTool**.

---

## 1. Resumen Cuantitativo de Parámetros por Modelo y Backbone (Medidos en PyTorch)

En todas las arquitecturas activas del repositorio, **el 100% de los parámetros instanciados en PyTorch tienen `requires_grad = True`**.

| Etapa y Modelo | Arquitectura / Backbone | Total de Parámetros | Parámetros Entrenables | Buffers No Entrenables | Peso Checkpoint |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Etapa 1 (ACTIVA): Pose del Aplicador** ([`ApplicatorPoseRiemannianNet`](../training/models.py)) | **`heatmap_kabsch`** (`KeypointHeatmapUNet3D`, 4 canales equivariantes) | **2.875.529** | **2.875.529 (100%)**\* | — | `36.88 MB` (`ep80`) |
| **Etapa 1 (legado): Pose del Aplicador** | `monai_resnet18` (`[8, 16, 32, 64]`) | **765.842** | **765.842 (100%)** | — | `~7.03 MB` |
| **Etapa 1 (alternativa): Pose del Aplicador** | `mednext` | **3.766.739** | **3.766.739 (100%)** | — | — |
| **Etapa 2 (ACTIVA): Agujas Intersticiales** ([`NeedleTrajectoryNet`](../training/needle_models.py) V4) | **Conv3D anisotrópica + `SpatialSoftArgmax2D` + `tip_head_1d` (`feat_c+4`)** | **202.214** | **202.214 (100%)** | `z_grid (32,)`, `grid_x/y (16×16)` | `820 KB` (`v4_cnn`) |

*\*Nota: en `heatmap_kabsch`, la rama `head_rot6d_delta` (`36.230` parámetros) se conserva instanciada únicamente por compatibilidad de `state_dict` y diagnóstico; desde `e08cb2d`, el `forward` calcula $R \in \text{SO}(3)$ mediante **Kabsch SVD uniforme analítico** (0 parámetros).*

### Desglose exacto por submódulo en los modelos activos

**Etapa 1 — `ApplicatorPoseRiemannianNet(backbone_type="heatmap_kabsch")` (`2.875.529`):**
- `backbone` (`KeypointHeatmapUNet3D`): `2.682.486`
- `local_feat_proj`: `54.528`
- `head_rot6d_delta` *(solo compatibilidad `state_dict`/diagnóstico)*: `36.230`
- `head_hinges` ($\theta_1, \theta_2 \in \text{SO}(2)^2$): `33.410`
- `head_iu_kinematics`: `17.923`
- `head_centroid_residual`: `16.771`
- `head_tips`: `16.643`
- `head_dummy`: `16.513`
- `film_gamma` (`512`) + `film_beta` (`512`): `1.024`

**Etapa 2 — `NeedleTrajectoryNet` V4 (`202.214`):**
- `stem` (Conv3D `(3,3,1)`, **solo canal 0 RM**): `9.632`
- `layer1` (`32 -> 64`): `55.424`
- `layer2` (`64 -> 64`, dilatación axial `(1,1,2)`): `110.720`
- `soft_argmax` (`SpatialSoftArgmax2D`, `16×16`): `66`
- `tip_head_1d` (`Conv1d`, entrada `feat_c + 4 = 68` canales): `24.193`
- `beta_head` (activa solo si `enforce_tangency=False`): `2.177`
- Parámetros escalares: `log_s_scale` (`1`), `tip_temp` (`1`).

> [!WARNING]
> **Eliminación de `proto_bank` y RBF en `NeedleTrajectoryNet`:** Los antiguos módulos `proto_bank`, `rbf_dtip`, `rbf_len`, `_curved_ray_dark_void_dtip` y el redondeo `nearest_5` fueron **eliminados** en los commits `e766efc` (Etapa 1) y `bc79bd8` (Etapa 2) porque provocaban memorización de los 14 casos y mantenían la CNN 3D de agujas sin entrenamiento efectivo (`head.5.weight == 0.0`).

---

## 2. Desglose Detallado Capa por Capa: ¿Qué se entrena?

### 2.1 En la Parte Convolucional (Backbones 3D)

#### Opción A: ResNet-18 3D Compacta (`monai_resnet18`)
Se entrenan todos los tensores convolucionales y de normalización:
1. **Stem inicial**:
   - `Conv3d(4, 8, kernel_size=7, stride=2, padding=3)`: $4 \times 8 \times 7^3 = 10.976$ pesos. Transforma la imagen RM ponderada en T2 concatenada con los 3 canales espaciales normalizados CoordConv3D $[-1, 1]^3$.
   - Parámetros afines de normalización (pesos de escala $\gamma$ y sesgo $\beta$).
2. **Capas residuales (`layer1`, `layer2`, `layer3`, `layer4`)**:
   - Cada capa contiene 2 bloques residuales básicos con convoluciones $3\times 3\times 3$.
   - Bloque 1 ($8$ canales): $8 \times 8 \times 27 = 1.728$ pesos por convolución.
   - Bloque 2 ($16$ canales): $8 \times 16 \times 27 = 3.456$ pesos en downsampling y $16 \times 16 \times 27 = 6.912$ en regular.
   - Bloque 3 ($32$ canales): $16 \times 32 \times 27 = 13.824$ pesos en downsampling y $32 \times 32 \times 27 = 27.648$ en regular.
   - Bloque 4 ($64$ canales): $32 \times 64 \times 27 = 55.296$ pesos en downsampling y $64 \times 64 \times 27 = 110.592$ en regular.
   - Todos los parámetros de `BatchNorm3d` / `GroupNorm` asociados.
3. **Capa lineal de proyección final**:
   - Conecta el mapa convolucional final a la dimensión del vector de características latente ($512$).

#### Opción B: MedNeXt / ConvNeXt 3D (`mednext` / `convnext3d`)
Se entrenan todos los bloques depthwise separables inspirados en Transformers:
1. **Stem Convolucional**:
   - `Conv3d(4, 16, kernel_size=3, stride=2, padding=1)`: $4 \times 16 \times 27 = 1.728$ pesos.
   - `GroupNorm(8, 16)`: parámetros de escala y desplazamiento.
2. **Convoluciones de Reducción (Downsamples)**:
   - Convoluciones $3\times 3\times 3$ con `stride=2` entre las etapas 1, 2, 3 y 4.
3. **Bloques MedNeXt 3D ([`MedNeXtBlock3D`](../training/models.py))**:
   - **Convolución Depthwise 3D**: `Conv3d(C, C, kernel_size=5, groups=C, padding=2)`: $C \times 5^3 = 125 \times C$ pesos. Captura contexto de gran campo receptivo sin mezcla entre canales.
   - **GroupNorm**: normalización sobre 8 grupos por muestra.
   - **Inverted Bottleneck**:
     - Expansión $1\times 1\times 1$: `Conv3d(C, 2C, kernel_size=1)`: $2 C^2$ pesos.
     - Activación no lineal: `GELU()`.
     - Compresión $1\times 1\times 1$: `Conv3d(2C, C, kernel_size=1)`: $2 C^2$ pesos.
   - **LayerScale Residual**: vector parametrizado aprendible $\vec{\gamma} \in \mathbb{R}^C$ inicializado en $10^{-6}$ que modula la contribución del bloque al residuo:
     $$x_{\text{out}} = x + \vec{\gamma} \odot \mathcal{F}_{\text{MedNeXt}}(x)$$
4. **Proyección Global**:
   - `Linear(128, 512)` + `LayerNorm(512)`: proyecta el vector promediado espacialmente hacia el espacio latente de representación.

#### En la Red de Agujas V4 ([`NeedleTrajectoryNet`](../training/needle_models.py))
1. **Stem anisotrópico**: `Conv3d(1, 32, kernel_size=(3, 3, 1))` + `GroupNorm(8, 32)` + `GELU` (dos bloques). Procesa **exclusivamente el canal 0 (RM)** para localización visual pura, evitando fugas del *prior* en el backbone.
2. **Capas convolucionales dilatadas**: `MaxPool3d((2,2,1))`, `layer1` ($32 \to 64$) y `layer2` ($64 \to 64$, dilatación axial `(1, 1, 2)`).
3. **Heatmap Conv `1×1×1` de [`SpatialSoftArgmax2D`](../training/needle_models.py)**: mapea los 64 canales a una superficie de activación `16×16` por corte con temperatura aprendible para extraer $(x'_m, y'_m)$ y confianza continua.
4. **Cabeza 1D longitudinal de punta (`tip_head_1d`)**: `Conv1d(68, 48, 5)` $\to$ `GroupNorm` + `GELU` $\to$ `Conv1d(48, 32, 5)` $\to$ `Conv1d(32, 1, 1)` sobre `[feat_prof (64), i_ctr@32×32, i_contrast, di_dz, prior_prof]`.

---

### 2.2 En la Parte Densa (Cabezas de Regresión y Modulación)

Las cabezas densas no son simples regresores lineales ingenuos, sino módulos estructurados que alimentan las variedades geométricas:

1. **Cabeza de Rotación Continua ([`head_rotation`](../training/models.py))**:
   - `Linear(512, 256)` $\to$ `LayerNorm(256)` $\to$ `ReLU` $\to$ `Linear(256, 6)`.
   - Entrena los pesos que generan los dos vectores directores $\vec{a}_1, \vec{a}_2 \in \mathbb{R}^3$ continuos.
2. **Cabeza de Traslación Desacoplada ([`head_translation`](../training/models.py))**:
   - `Linear(512, 256)` $\to$ `LayerNorm(256)` $\to$ `ReLU` $\to$ `Linear(256, 3)`.
   - Salida lineal pura no acotada (sin saturación de gradientes).
3. **Cabeza de Ángulos de Bisagras ([`head_hinges`](../training/models.py))**:
   - `Linear(512, 128)` $\to$ `LayerNorm(128)` $\to$ `ReLU` $\to$ `Linear(128, 2)`: predice la apertura de los ovoides $(\theta_1, \theta_2) \in \text{SO}(2)^2$.
4. **Cabezas de Puntas y Clasificación Auxiliar**:
   - `head_tips`: `Linear(512, 64) -> Linear(64, 3)` para avances milimétricos.
   - `head_dummy`: `Linear(512, 64) -> Linear(64, 1)` para predicción de presencia de dummies.
5. **Modulación FiLM ([`film_gamma`](../training/models.py), [`film_beta`](../training/models.py))**:
   - `Linear(1, 512)`: capas afines que modulan los mapas profundos según la presencia o ausencia de estiletes acuosos en los lúmenes:
     $$\tilde{\vec{h}} = \vec{h} \odot (1 + \vec{\gamma}) + \vec{\beta}$$
6. **Cabeza `beta_head` de Agujas ([`NeedleTrajectoryNet.beta_head`](../training/needle_models.py))**:
   - `Linear(66, 32)` $\to$ `GELU` $\to$ `Linear(32, 1)` (solo activa cuando `enforce_tangency=False`; con `enforce_tangency=True` se fija $\beta = 1$, $a_1 = 0$).
   - *(Las antiguas cabezas `rbf_dtip` y `rbf_len` fueron eliminadas en `bc79bd8`.)*

---

## 3. ¿Qué componentes NO se entrenan (Componentes Analíticos y Buffers)?

Es crucial comprender que gran parte de la precisión y capacidad de generalización del sistema proviene de componentes **completamente libres de pesos aprendibles**, que operan de forma exacta mediante leyes físicas y geometría diferencial:

```
+-----------------------------------------------------------------------------------+
| COMPONENTES ANALÍTICOS Y BUFFERS ACTIVOS (0 PARÁMETROS ENTRENABLES)               |
+-----------------------------------------------------------------------------------+
| 1. Canales Físicos Equivariantes (Etapa 1) -->  extract_equivariant_channels      |
| 2. Alineación Rígida SVD (Etapa 1, e08cb2d)-->  kabsch_align_so3 (SO(3), det=+1)  |
| 3. Proyección Ortogonal Gram-Schmidt 6D    -->  rotation_6d_to_matrix (legado/dx) |
| 4. Decodificador Cinemático Diferenciable  -->  decode_forward_kinematics (SE(3)) |
| 5. Muestreo Continuo Soft-Argmax 2D        -->  SpatialSoftArgmax2D (grid_x, y)   |
| 6. Ajuste Parabólico en Voladizo (Etapa 2) -->  _fit_cantilever_deflection (a1=0) |
| 7. Fusión Bayesiana MAP + Cota PVE         -->  NeedleTrajectoryNet.forward       |
| 8. Inversión Analítica de Longitud de Arco -->  sample_needle_trajectory_torch    |
+-----------------------------------------------------------------------------------+
```

### Detalle de los Módulos Analíticos Libres de Pesos:

1. **Alineación Rígida Kabsch SVD Uniforme ([`kabsch_align_so3`](../training/models.py), commit `e08cb2d`)**:
   - Calcula $R \in \text{SO}(3)$ en `float32` con guardia de reflexión ($\det R = +1$) y `fallback_R` directamente sobre los 6 puntos clave intracavitarios predichos por DSNT, eliminando el sesgo angular de `head_rot6d_delta`.
2. **Proyección de Gram-Schmidt a $\text{SO}(3)$ ([`rotation_6d_to_matrix`](../training/models.py))**:
   - Conservada para backbones legados y diagnóstico (`head_rot6d_delta`). Garantiza $\det(R) = +1$ y $R^\top R = I$.
3. **Decodificador Cinemático Directo ([`decode_forward_kinematics`](../training/models.py))**:
   - Multiplica las matrices de rotación $R \in \text{SO}(3)$ y traslación $\vec{t} \in \mathbb{R}^3$ por las coordenadas CAD del tándem y ovoides.
4. **Rejilla Continua de Sub-Píxel en [`SpatialSoftArgmax2D`](../training/needle_models.py)**:
   - Buffers constantes (`grid_x`, `grid_y`, `16×16`) y `z_grid (32,)`. No reciben gradientes.
5. **Ajuste Parabólico en Voladizo ([`_fit_cantilever_deflection`](../training/needle_models.py))**:
   - Ajusta analíticamente $x'(z) = c_x z^2, \; y'(z) = c_y z^2$ ponderado por confianza de cada corte, exactamente equivariante a rotaciones acimutales $\phi$ de 360° y respetando $a_1 = 0$.
6. **Fusión Analítica Bayesiana MAP con Cota PVE ([`NeedleTrajectoryNet.forward`](../training/needle_models.py))**:
   - Combina el *prior* de regla (`L_tool`, `sigma_tool_default = 2.5 mm`) y la media/varianza de la distribución 1D visual (`tip_head_1d`), acotando inferiormente la varianza visual por el efecto de volumen parcial $\sigma_{\text{PVE}}^2 = (s_z / \sqrt{12})^2$.
7. **Inversión Analítica de Longitud de Arco ([`sample_needle_trajectory_torch`](../training/needle_models.py))**:
   - Reconstruye los 20 puntos de la trayectoria cuadrática respetando la longitud de arco real $\hat{L}_{\text{MAP}}$ y la tangencia estricta ($a_1 = 0$).

*(Los antiguos componentes `proto_bank`, `rbf_dtip`, `rbf_len` y `_curved_ray_dark_void_dtip` fueron eliminados en `e766efc` y `bc79bd8`.)*

---

## 4. Justificación Teórica: ¿Por qué entrenar todo de extremo a extremo en vez de congelar capas?

Existen tres razones técnicas de peso por las cuales congelar capas convolucionales o utilizar *fine-tuning* parcial degradaría el rendimiento del sistema:

1. **Incompatibilidad del Dominio de Imagen (No existe un ImageNet para RM ginecológica 3D)**:
   - Los pesos preentrenados genéricos (e.g., modelos entrenados en tomografía axial computarizada de tórax o resonancia magnética cerebral) carecen de los filtros necesarios para detectar artefactos de susceptibilidad en titanio, vacíos de señal en plásticos de calibre milimétrico y contrastes de solución de sulfato de cobre en ovoides ginecológicos.
   - Las primeras capas deben especializarse en detectar las interfases de contraste hipointensas específicas del implante de braquiterapia.
2. **Arquitecturas Compactas Diseñadas contra el Sobreajuste**:
   - El motivo principal para congelar capas en visión por computador tradicional es evitar el sobreajuste cuando se utilizan redes masivas (e.g., ResNet-50 con $25\text{ M}$ de parámetros) sobre pocos datos.
   - En **UtrechtTool**, resolvimos este problema compactando el backbone a solo $\sim 0.8\text{ M}$ de parámetros en ResNet y $\sim 0.35\text{ M}$ en MedNeXt. Con esta escala, la capacidad de la red coincide exactamente con la complejidad de la tarea sin peligro de memorizar el ruido de los pacientes.
3. **Acoplamiento Coherente entre Características Convolucionales y Variedades Riemannianas**:
   - Si se congelase el backbone convolucional y solo se entrenaran las cabezas densas, los vectores latentes extraídos no tendrían ninguna presión de gradiente para ser equivariantes a la rotación $\text{SO}(3)$ ni para facilitar el desacoplamiento de la traslación $\mathbb{R}^3$.
   - El entrenamiento de extremo a extremo fuerza a los filtros convolucionales a aprender mapas de activación que facilitan directamente la minimización de la pérdida geodésica de Lie y la pérdida cinemática MTRE.
4. **Eficiencia Temporal**:
   - El entrenamiento de las 80 épocas completas toma menos de **10 a 12 minutos en una GPU moderna** (e.g. RTX 4090 / A100 / ThinkStation P8). Congelar capas no ofrecería ningún beneficio computacional perceptible y comprometería la convergencia submilimétrica.
