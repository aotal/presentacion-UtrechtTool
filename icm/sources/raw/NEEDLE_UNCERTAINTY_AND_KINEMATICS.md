# Modelado de Incertidumbre de Inserción, Cinemática Elástica y Fusión Bayesiana MAP de Agujas en Braquiterapia Ginecológica de Utrecht

## 1. Introducción y Justificación Clínica

En los procedimientos de braquiterapia ginecológica intersticial guiada por resonancia magnética (RM) con el aplicador de Utrecht, la reconstrucción precisa de la trayectoria de los catéteres intersticiales es crítica para garantizar una dosimetría conforme al tumor y evitar toxicidad en órganos de riesgo (recto, vejiga y sigmoide).

Históricamente, los sistemas de planificación de tratamientos y las herramientas de reconstrucción geométrica han asumido una **longitud de inserción rígida y fija**, determinada únicamente por la lectura de la escala graduada (regla milimétrica) de la herramienta de inserción mecánica empleada por el radioncólogo (e.g. 30 mm, 35 mm, 40 mm). 

Sin embargo, la práctica clínica evidencia que este supuesto rígido introduce discrepancias sustanciales debido a:
1. **Resistencia tisular y miometrial**: En anatomías fibróticas o tumores voluminosos, la aguja puede encontrar una barrera mecánica que impide alcanzar la profundidad nominal marcada en la regla o induce un rebote elástico (*spring-back*).
2. **Holgura angular del canal guía (*guide channel clearance*)**: El catéter de plástico o titanio presenta una ligera tolerancia mecánica dentro del canal curvo del ovoide (~1.0° - 2.5°), lo que permite una inclinación no nula a la salida del canal.
3. **Variabilidad manual y paralaje**: Lectura subjetiva de las marcas de la regla de inserción en quirófano.
4. **Artefactos en RM**: Pérdida de señal (vacío de señal) y artefactos de susceptibilidad en la punta del catéter que dificultan su delimitación unívoca en las secuencias T2/T1.

### Evidencia Empírica de los Casos Clínicos Anotados

El análisis de 24 catéteres intersticiales activos procedentes de 4 casos clínicos reales (`IU6CurvaO20N35`, `IU6CurvaO20N40`, `IU6RectaO20N30`, `IUCurvaO20N30`) y el conjunto completo de 15 casos auditados arrojó las siguientes métricas cuantitativas:
- **Sesgo mecánico medio**: $\overline{\Delta L} = -5.34 \text{ mm}$ (los catéteres quedan sistemáticamente más cortos que la marca nominal de la regla).
- **Desviación estándar de la herramienta**: $\sigma_{\text{tool}} = 5.17 \text{ mm}$.
- **Discrepancia máxima observada**: $-15.38 \text{ mm}$ (una aguja con lectura de regla de 40 mm penetró en realidad solo 24.62 mm en el tejido).
- **Rango clínico**: $[-15.38 \text{ mm}, +0.87 \text{ mm}]$.

> [!CAUTION]
> Asumir la longitud nominal rígida $L_{\text{nom}}$ en un catéter con $\Delta L = -15.38\text{ mm}$ desplazaría las posiciones de parada (*dwell positions*) de la fuente radiactiva fuera del catéter o proyectaría dosis letal en la luz vaginal o en órganos de riesgo.

> [!IMPORTANT]
> **Actualización tras auditoría limpia (2026-12-26, `14` RM únicas / `84` agujas activas):** Tras deduplicar `IU6CurvaO20N40` y revalidar `IUCurvaO20N30` (`110298-06`), la estadística global de `temp/Monai_iu_v2/cases/` muestra:
> - $L_{\text{nom}}$: `33.57 ± 3.50 mm` (`30–40 mm`); $L_{\text{fit}}$: `32.61 ± 5.34 mm` (`16.32–41.73 mm`).
> - $\Delta L = -0.96 \pm 3.14\text{ mm}$ (mediana `-0.04 mm`, mín `-13.68 mm`, máx `+2.28 mm`); deflexión `2.56 ± 1.50 mm` (mediana `2.34 mm`, máx `6.70 mm`).
> - Las retracciones severas se concentran en `IUCurvaO20N30` (`ΔL = -2.3` a `-13.7 mm`) y `IU6RectaO20N30` (`ΔL = +0.9` a `-12.5 mm`), lo que explica el comportamiento del Fold 3 en 5-fold CV.
> - En **`NeedleTrajectoryNet` V4 (`844b80e`)**, el valor por defecto del prior Bayesiano MAP se ajustó a **`sigma_tool_default = 2.5 mm`** (antes `5.17 mm`), superando a V2 en los 5 pliegues; sigue siendo configurable en la GUI de 3D Slicer. Véase [`MODELOS_IA_Y_HOJA_RUTA_CLINICA.md`](MODELOS_IA_Y_HOJA_RUTA_CLINICA.md).

---

## 2. Cinemática Elástica y Regularización de Holgura de Canal

### 2.1 Sistema de Coordenadas Local del Conector
Para cada canal de aguja en el ovoide (5 canales por ovoide, 10 posibles en total), se define un conector local $T_{\text{conn}} \in SE(3)$ en la boca de salida:
- Origen $p_0$: Centro del orificio de salida en la superficie del ovoide.
- Eje $Z'$: Vector tangente al canal guía en la salida, apuntando hacia el exterior del ovoide.
- Eje $X'$: Orientado canónicamente en el plano de flexión acimutal de la aguja.

### 2.2 Descomposición Planar y Determinación Canónica de $\phi$
Dado un conjunto de puntos anotados en coordenadas locales $P = [x_i, y_i, z_i]$ ($z_i > 0$):
1. Se proyectan las coordenadas al plano transversal $XY$: $P_{xy} \in \mathbb{R}^{M \times 2}$.
2. Se extrae el eje principal de deflexión mediante Descomposición en Valores Singulares (SVD):
   $$P_{xy} = U \Sigma V^T \implies v = V_{:, 0}$$
3. Se orienta canónicamente el signo de $v$ de modo que la deflexión proyectada en la punta ($z_{\text{tip}}$) sea estrictamente no negativa:
   $$\text{si } \langle P_{xy}(\text{tip}), v \rangle < 0 \implies v \leftarrow -v$$
4. El ángulo acimutal de flexión es:
   $$\phi = \text{atan2}(v_y, v_x) \in [-\pi, \pi]$$
5. La rotación de las coordenadas al plano intrínseco de flexión $X'Z'$ viene dada por:
   $$x'_i = x_i \cos \phi + y_i \sin \phi, \quad z'_i = z_i$$

### 2.3 Modelo Elástico de Grado 2 y Regularización Ridge ($\lambda_{a_1}$)
La curva elástica de la aguja en el plano $X'Z'$ se modela como un polinomio cuadrático:
$$x'(z') = a_2 z'^2 + a_1 z'$$
donde:
- $a_2$: Coeficiente de curvatura cuadrática, derivado de la teoría de vigas empotradas bajo deflexión elástica pura ($a_2 \approx \frac{F}{2EI}$).
- $a_1$: Pendiente en el origen $z'=0$. Representa la inclinación a la salida del canal guía:
   $$\alpha_0 = \arctan(a_1)$$

#### Condiciones de Frontera:
1. **Empotramiento Rígido Estricto (`enforce_tangency=True`)**:
   Fuerza $a_1 = 0 \implies x'(z') = a_2 z'^2$.
   $$a_2 = \frac{\sum z_i'^2 x_i'}{\sum z_i'^4}$$
2. **Holgura Elástica con Prior Bayesiano Ridge (`lambda_a1 > 0`)**:
   En la realidad mecánica, existe una holgura angular de hasta $\pm 2.5^\circ$. Para evitar que un único punto de control o ruido en la punta haga divergir $a_1$, se formula una regresión Ridge regularizada:
   $$\min_{a_1, a_2} \left[ \sum_{i=1}^M \left( x_i' - (a_2 z_i'^2 + a_1 z_i') \right)^2 + \lambda_{a_1} a_1^2 \right]$$
   En forma matricial:
   $$\begin{pmatrix} a_2 \\ a_1 \end{pmatrix} = \left( M^T M + \begin{pmatrix} 0 & 0 \\ 0 & \lambda_{a_1} \end{pmatrix} \right)^{-1} M^T x'$$
   con $M = [z'^2, z']$. 
   Para $\lambda_{a_1} = 100.0$:
   - Si $M=1$ (un solo punto anotado): $a_1 \to 0$ automáticamente (comportamiento de viga empotrada idéntico a la física clásica).
   - Si $M > 1$: absorbe suavemente la holgura angular mecánica real sin sobreajuste.

---

## 3. Integración Analítica de Longitud de Arco e Inversión Instantánea

La longitud de arco acumulada $s(z')$ a lo largo de la curva parabólica no requiere cuadraturas numéricas discretas lentas; se calcula analíticamente en forma cerrada:

$$ds = \sqrt{1 + \left(\frac{dx'}{dz'}\right)^2} dz' = \sqrt{1 + (2 a_2 z' + a_1)^2} \, dz'$$

Efectuando el cambio de variable $u = 2 a_2 z' + a_1$, $du = 2 a_2 dz'$:
$$\int \sqrt{1 + u^2} \, du = \frac{1}{2} u \sqrt{1 + u^2} + \frac{1}{2} \ln \left( u + \sqrt{1 + u^2} \right) = \frac{1}{2} \left[ u \sqrt{1 + u^2} + \operatorname{arcsinh}(u) \right]$$

Por tanto, para $z' \in [0, z_{\text{end}}]$:
$$s(z') = \frac{1}{4 a_2} \left[ u(z') \sqrt{1 + u(z')^2} + \operatorname{arcsinh}(u(z')) - \left( a_1 \sqrt{1 + a_1^2} + \operatorname{arcsinh}(a_1) \right) \right]$$

### Inversión Analítica $z'(s)$ por Newton-Raphson
Para encontrar la coordenada $z_{\text{end}}$ que corresponde a una longitud de arco objetivo $L_{\text{target}}$:
$$g(z') = s(z') - L_{\text{target}} = 0, \quad g'(z') = \frac{ds}{dz'} = \sqrt{1 + (2 a_2 z' + a_1)^2}$$

La iteración de Newton-Raphson:
$$z'_{k+1} = z'_k - \frac{s(z'_k) - L_{\text{target}}}{\sqrt{1 + (2 a_2 z'_k + a_1)^2}}$$
- Punto de partida: $z'_0 = L_{\text{target}}$.
- Convergencia: Cuadrática, alcanzando precisión de máquina en menos de 4 iteraciones (< 0.05 ms).

---

## 4. Pipeline de Entrenamiento en MONAI y Mejoras Arquitectónicas

### 4.1 Alineación Estricta de Sistemas de Coordenadas: Reflexión LPS a RAS
Las imágenes de RM procedentes de DICOM y 3D Slicer utilizan una matriz de dirección anatómica LPS con convención $\operatorname{diag}(-1, -1, 1)$. Al aplicar la transformación canónica de MONAI `Orientationd(keys=["image"], axcodes="RAS")`, la cuadrícula de vóxeles sufre una inversión reflexiva en los ejes $X$ e $Y$.
Para evitar inconsistencias geométricas, se implementó `convert_targets_lps_to_ras`, que premultiplica todas las matrices de pose en $SE(3)$ y las coordenadas 3D de las agujas por la matriz métrica:
$$M = \begin{pmatrix} -1 & 0 & 0 & 0 \\ 0 & -1 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}$$
garantizando equivariance física rigurosa entre las intensidades de imagen y las matrices de pose del aplicador y agujas.

### 4.2 Resolución Espacial y Campo de Visión Axial (Z-FOV)
La configuración de remuestreo estándar utiliza `target_spacing = (1.0, 1.0, 2.25) mm` junto con `spatial_size = (160, 160, 64)`. Esto proporciona un volumen físico de $160 \times 160 \times 144 \text{ mm}$, asegurando que las bases de los ovoides ($z \approx -36.1\text{ mm}$) y los puntos de inserción más caudales ($z \approx -45.4\text{ mm}$) queden íntegramente contenidos dentro del tensor sin truncamiento.

### 4.3 Recortes Cilíndricos a Profundidad Física Fija ($Z_{\max} = 50.0\text{ mm}$)
Para desacoplar el volumen de recorte local de los errores o incertidumbres en la longitud nominal $L_{\text{tool}}$, `extract_needle_cylindrical_crops` muestrea un prisma cilíndrico de profundidad fija $Z_{\max} = 50.0\text{ mm}$ orientado según el eje $+Z$ del canal de salida del conector.
Además, se añade un **segundo canal de entrada (Soft Tool Prior)** que codifica de forma suave la penetración esperada mediante una gaussiana en $z = L_{\text{tool}}$:
$$C_{\text{prior}}(x', y', z') = \exp\left( -\frac{(z' - L_{\text{tool}})^2}{2 \sigma_z^2} \right)$$
lo que permite a la red beneficiarse de la información a priori de la herramienta sin sufrir discontinuidades en caso de discrepancia severa.

### 4.4 Data Augmentation Físico de Incertidumbre de Herramienta
Implementado en `training.dataset.NeedleInsertionToolUncertaintyAugmentationd`:
1. **Modelo de Mezcla Clínica Bi-modal**:
   - **80% Inserción Normal**: $L_{\text{tool}} \sim \mathcal{N}(L_{\text{fitted}}, \sigma_{\text{fine}}^2)$ con $\sigma_{\text{fine}} = 1.5\text{ mm}$ (calibrado directamente con la dispersión fina de las anotaciones interactivas).
   - **20% Resistencia Tisular / Retracción**: Simula la penetración incompleta debida a tejido fibrótico o tope en miometrio ($L_{\text{tool}} > L_{\text{fitted}}$), modelando perturbaciones asimétricas de hasta $15\text{ mm}$.
2. **Modality Dropout ($p = 0.15$)**:
   En el 15% de los lotes de entrenamiento, la longitud de la herramienta se oculta por completo ($L_{\text{tool}} = 0$, $\text{mask}_{\text{tool}} = 0$), forzando a la rama visual de la red convolucional a localizar la punta del catéter exclusivamente a partir de las intensidades de vóxel de la resonancia magnética.
3. **Perturbación en el Álgebra de Lie $\mathfrak{se}(3)$**:
   Inyección de ruido gaussiano estocástico en la pose del conector ($\sigma_{\text{rot}} = 1.0^\circ, \sigma_{\text{trans}} = 0.5 \text{ mm}$) mediante exponenciación en $\mathfrak{se}(3)$, dotando al modelo de inmunidad frente a variaciones de registro de los ovoides procedentes de la Etapa 1.

---

## 5. Formulación de Pérdidas Probabilísticas (`training/needle_losses.py`)

### 5.1 Pérdida Gaussiana Heterocedástica de Discrepancia ($\Delta L$)
Para permitir que la red exprese su nivel de confianza en la detección visual de la punta:
$$\mathcal{L}_{\Delta L} = \frac{1}{2} \exp(-s_L) (\Delta L_{\text{pred}} - \Delta L_{\text{true}})^2 + \frac{1}{2} s_L$$
donde $s_L = \log(\sigma_{\text{pred}}^2)$ es la log-varianza predicha por una rama densa dedicada.
- Si la punta está ocluida o fuera de corte: la red predice un $s_L$ alto, evitando penalizaciones drásticas de gradiente.
- El término $\frac{1}{2} s_L$ actúa como regularizador de entropía, evitando que la red colapse prediciendo incertidumbre infinita en todos los vóxeles.

### 5.2 Pérdida Circular de Von Mises para el Plano Acimutal ($\phi$)
Para evitar la discontinuidad periódica de salto en $\pm \pi$:
$$\mathcal{L}_\phi = 1 - \cos(\phi_{\text{pred}} - \phi_{\text{true}})$$
o mediante la representación vectorial 2D unitaria $[\cos \phi, \sin \phi]$:
$$\mathcal{L}_\phi = 1 - \langle \hat{u}_{\text{pred}}, u_{\text{true}} \rangle$$

### 5.3 Pérdida de Curvatura Elástica y Holgura Ridge
$$\mathcal{L}_{\text{curv}} = \operatorname{SmoothL1}(w_{a2} a_{2,\text{pred}}, w_{a2} a_{2,\text{true}}) + \operatorname{SmoothL1}(a_{1,\text{pred}}, a_{1,\text{true}}) + \frac{\lambda_{a_1}}{200} a_{1,\text{pred}}^2$$

### 5.4 Pérdida Geodésica Riemanniana en $SE(3)$
Para la pose del pivot del soporte y los ovoides:
$$\mathcal{L}_{SE(3)} = w_R d_{SO(3)}^2(R_{\text{pred}}, R_{\text{true}}) + w_t \| t_{\text{pred}} - t_{\text{true}} \|_2^2$$
donde $d_{SO(3)} = \arccos \left( \operatorname{clamp}\left( \frac{\operatorname{tr}(R_{\text{pred}}^T R_{\text{true}}) - 1}{2}, -1, 1 \right) \right)$.

---

## 6. Fusión Analítica Maximum A Posteriori (MAP) en Inferencia

Durante la inferencia clínica en tiempo real, el sistema dispone de:
1. **Prior de la regla graduada**: $L \sim \mathcal{N}(L_{\text{tool}}, \sigma_{\text{tool}}^2)$ ($\sigma_{\text{tool}} = 1.5\text{ mm}$ en caso nominal, o $\infty$ si dropout).
2. **Verosimilitud visual del modelo AI**: $L \mid \text{RM} \sim \mathcal{N}(L_{\text{tool}} + \Delta \hat{L}_{\text{net}}, \hat{\sigma}_{\text{net}}^2)$ ($\hat{\sigma}_{\text{net}} = \exp(0.5 s_L)$).

Gracias a la conjugacidad analítica gaussiana, la distribución posterior $P(L \mid \text{RM}, L_{\text{tool}})$ tiene una solución en forma cerrada instantánea:

$$\hat{L}_{\text{MAP}} = \frac{ \frac{\text{mask}_{\text{tool}}}{\sigma_{\text{tool}}^2} L_{\text{tool}} + \frac{1}{\hat{\sigma}_{\text{net}}^2} (L_{\text{tool}} + \Delta \hat{L}_{\text{net}}) }{ \frac{\text{mask}_{\text{tool}}}{\sigma_{\text{tool}}^2} + \frac{1}{\hat{\sigma}_{\text{net}}^2} }$$

$$\sigma_{\text{MAP}} = \sqrt{ \frac{1}{\frac{\text{mask}_{\text{tool}}}{\sigma_{\text{tool}}^2} + \frac{1}{\hat{\sigma}_{\text{net}}^2}} }$$

### Casos Límite:
- **Punta nítida en RM** ($\hat{\sigma}_{\text{net}} \ll \sigma_{\text{tool}}$): $\hat{L}_{\text{MAP}} \to L_{\text{tool}} + \Delta \hat{L}_{\text{net}}$ (la lectura de RM corrige completamente la regla).
- **Punta difusa o corte faltante** ($\hat{\sigma}_{\text{net}} \gg \sigma_{\text{tool}}$): $\hat{L}_{\text{MAP}} \to L_{\text{tool}}$ (el sistema retrocede suavemente y de forma segura a la regla clínica).
- **Sin dato de regla disponible** ($\text{mask}_{\text{tool}} = 0$): $\hat{L}_{\text{MAP}} = L_{\text{visual}} = \hat{L}_{\text{net}}$.
- **Reducción de incertidumbre**: $\sigma_{\text{MAP}} < \min(\sigma_{\text{tool}}, \sigma_{\text{net}})$, combinando óptimamente ambas fuentes de información.

---

## 7. Estado y Actualización de los Anotadores Clínicos

Tanto la extensión de 3D Slicer (`UtrechtTool`) como la aplicación independiente empotrada (`UtrechtAnnotator`) han sido actualizadas y verificadas al 100%:

### 7.1 Panel de QA y Alertas en Tiempo Real
Al mover o ajustar cualquier punto de control de una aguja, la interfaz recalcula en tiempo real (< 1 ms):
`[NEEDLE1R] ● OPTIMAL | L_nom: 35.0mm | L_fit: 35.7mm (ΔL: +0.7mm) | α0: 0.0° | Defl: 3.3mm | R_min: 189.4 mm | RMSE: 0.12mm`

### 7.2 Semáforo Clínico de Discrepancia:
- 🟢 **Verde** ($|\Delta L| \le 2.5 \text{ mm}$): Concordancia óptima entre la marca de quirófano y los puntos en imagen.
- 🟠 **Ámbar** ($2.5 < |\Delta L| \le 5.0 \text{ mm}$): `● REVISAR LONGITUD` — Desviación moderada. Se aconseja al usuario verificar la posición de la punta.
- 🔴 **Rojo** ($|\Delta L| > 5.0 \text{ mm}$): `● DISCREPANCIA LONGITUD` — Alerta crítica. El modelo detecta una discrepancia superior a la desviación estándar clínica habitual, previniendo errores dosimétricos.

### 7.3 Parámetros Configurables en Interfaz:
- **Regularización Elástica ($\lambda_{a_1}$)**: Permite seleccionar entre empotramiento estricto ($a_1 = 0$) o absorción elástica de holgura ($\lambda_{a_1} = 100.0$).
- **Checkbox `Usar Longitud Real Ajustada` (`use_fitted_length`)**: Permite reconstruir la malla 3D y el canal de transferencia del catéter utilizando la penetración real ($L_{\text{fit}}$) en lugar de truncarlo a la longitud nominal ($L_{\text{nom}}$).

---

## 8. Resumen de Estructura de Tensores (`targets_geomstats.npz`)

| Tensor | Forma | Tipo | Descripción |
| :--- | :--- | :--- | :--- |
| `needles_nominal_lengths` | `[10]` | `float32` | Longitud prescrita en la regla de inserción (mm). |
| `needles_fitted_lengths` | `[10]` | `float32` | Longitud de arco real ajustada desde las marcas (mm). |
| `needles_delta_L` | `[10]` | `float32` | Discrepancia $\Delta L = L_{\text{fit}} - L_{\text{nom}}$ (mm). |
| `needles_poly2` | `[10, 4]` | `float32` | Parámetros $[a_2, a_1, \phi, z_{\text{end}}]$. |
| `needles_connectors_SE3` | `[10, 4, 4]` | `float32` | Matrices de transformación homogénea de los conectores de salida. |
| `needles_sampled_arc_pts` | `[10, 20, 3]` | `float32` | 20 puntos cartesianos 3D muestreados a lo largo de cada arco. |
| `support_pivot_SE3` | `[4, 4]` | `float32` | Matriz homogénea en $SE(3)$ del pivot del aplicador. |
| `hinge_angles_rad` | `[2]` | `float32` | Ángulos de articulación de los ovoides $[\theta_1, \theta_2]$ (rad). |

---

## 9. Detección y Refinamiento Automático de Punta por Perfil 1D de Intensidades en RM

Para asistir al usuario en la delimitación objetiva de la punta del catéter y evitar depender exclusivamente de la lectura de la regla o del criterio subjetivo de visualización en cortes oblicuos, se ha implementado un detector analítico de punta basado en el perfil 1D de niveles de gris a lo largo de la trayectoria curvada de la aguja:

### 9.1 Fundamento Físico de Contraste en RM
- **Interior del catéter / lumen**: Presenta un vacío de señal característico (hipointenso, valores de vóxel bajos).
- **Parénquima / Estroma tisular circundante**: Presenta mayor señal en secuencias T2/T1 (valores de vóxel medios a altos).
- **Transición de la punta**: Al avanzar desde la base ($s = 0$) hacia la punta distal ($s = L$), el cruce de la aguja al tejido anatómico produce un **escalón ascendente brusco en la intensidad**, manifestado como un pico positivo en la primera derivada $\frac{d\bar{I}}{ds} > 0$.

### 9.2 Muestreo Vectorizado y Promedio Transversal
A lo largo de la curva parabólica $s \in [s_{\text{min}}, s_{\text{max}}]$ con paso $\Delta s = 0.25\text{ mm}$:
1. Se calcula la posición 3D $p_{\text{RAS}}(s)$ y los vectores normal $\mathbf{n}_{\text{RAS}}(s)$ y binormal $\mathbf{b}_{\text{RAS}}(s)$ al eje del catéter.
2. Se muestrea no solo el centro, sino 4 puntos en un pequeño disco transversal ($r = 0.5\text{ mm}$), promediando las intensidades interpoladas trilinealmente en NumPy:
   $$\bar{I}(s) = \frac{1}{M} \sum_{m=1}^M I(p_m)$$
   Esto confiere total robustez frente al ruido de vóxel y a pequeñas desalineaciones de trazado.

### 9.3 Detección y Ponderación Bayesiana
1. Suavizado gaussiano 1D ($\sigma = 1.2\text{ mm}$) y cómputo numérico del gradiente $D(s) = \frac{d\bar{I}_{\text{smooth}}}{ds}$.
2. Detección de picos locales ascendentes ($D(s) > 0$).
3. Puntuación de cada candidato combinando el salto neto de contraste ($\Delta I = \bar{I}_{\text{tissue}} - \bar{I}_{\text{lumen}}$), la magnitud del gradiente y el prior gaussiano clínico centrado en $L_{\text{nom}} - 4\text{ mm}$:
   $$\operatorname{Score}(s_k) = \Delta I \cdot D(s_k) \cdot \exp\left( -\frac{(s_k - (L_{\text{nom}} - 4.0))^2}{2 \sigma_{\text{prior}}^2} \right)$$
4. La longitud óptima seleccionada $L_{\text{detected}}$ se mapea inmediatamente a coordenadas físicas 3D $p_{\text{tip, RAS}}$ mediante [`compute_needle_tip_ras`](file:///c:/Users/25166122M/github/UtrechtTool/UtrechtTool/dataset_exporter.py).

### 9.4 Integración en la Interfaz de Usuario
- **Botón `🔍 Detectar Punta en RM`**: Muestrea el volumen de RM activo, calcula el perfil y muestra el resultado en el panel de QA:
  `🔍 [NEEDLE1R] Punta en RM: 30.5 mm (ΔL: -4.5 mm, Confianza: 88%). Pulsa '⚡ Auto-Ajustar Punta' para aplicar.`
- **Botón `⚡ Auto-Ajustar Punta`**: Desplaza instantáneamente el punto de la punta del catéter en el nodo Markups a la coordenada 3D física detectada y recalcula la curva en tiempo real, pasando el semáforo a verde.

---

## 10. Auditoría y Rescate de Casos Clínicos Problemáticos

### 10.1 Causa Raíz del Problema en Exportación Slicer
Al auditar los 4 casos clínicos almacenados en formato Slicer (`IU6CurvaO20N35`, `IU6CurvaO20N40`, `IU6RectaO20N30`, `IUCurvaO20N30`), se detectó que los archivos `targets_geomstats.npz` originales contenían ángulos acimutales $\phi \equiv 0.0^\circ$ de forma espuria y transformaciones de conectores incorrectas.
El diagnóstico matemático reveló que los nodos de transformación `NEEDLE*T.h5` guardados por 3D Slicer ya incorporaban la rotación acimutal:
$$T_{\text{needle}} = T_{\text{connector}} \cdot R_z(\phi)$$
Al desproyectar los puntos de control anotados utilizando $T_{\text{needle}}^{-1}$, la componente de deflexión transversal rotaba en sentido inverso $-\phi$, colapsando toda la curvatura sobre el eje local $X$ ($y \approx 0$).

### 10.2 Cinemática Inversa y Reconstrucción Rigurosa
Mediante la herramienta [`tools/rescue_slicer_cases.py`](file:///c:/Users/25166122M/github/UtrechtTool/tools/rescue_slicer_cases.py), se aplicó una cinemática inversa exacta:
1. **Resolución de Ángulos de Articulación $(\theta_1, \theta_2)$**: Determinados a partir de las matrices $SE(3)$ de los ovoides con tolerancia angular $< 0.05^\circ$.
2. **Reconstrucción del Conector Físico $T_{\text{connector}}$**: Obtenido a partir de las posiciones de diseño de los canales del aplicador en `UtrechtConfiguration.json`.
3. **Recuperación de $\phi$ Real**: Se recuperaron los ángulos acimutales verdaderos $\phi \in [-170^\circ, +165^\circ]$ para los 24 catéteres activos.
4. **Muestreo de Curva con Precisión Numérica**: Se muestrearon 20 puntos equiespaciados hasta la longitud real $L_{\text{fitted}}$, logrando un error de posición en la punta de $2.15 \times 10^{-13}\text{ mm}$ respecto a la anotación del experto.
5. **Generación de Archivos de Sesión**: Se crearon los archivos `*_utrecht_session.json` correspondientes, permitiendo la recarga sin pérdidas tanto en Slicer como en `UtrechtAnnotator`.

---

## 11. Integración del Espesor de Corte y Anisotropía de Vóxel en la Incertidumbre Longitudinal

### 11.1 Magnitud de la Anisotropía en Pelvis Ginecológica
Las secuencias clínicas de resonancia magnética en braquiterapia ginecológica (habitualmente T2 TSE en plano axial o coronal oblicuo) presentan una marcada **anisotropía de vóxel**:
- Espaciado en el plano de corte ($XY$): $s_x \approx 0.3125\text{ mm}, s_y \approx 0.3125\text{ mm}$ (alta resolución en plano).
- Espaciado entre cortes ($Z$ / espesor de corte + gap): $s_z \approx 2.70 - 3.00\text{ mm}$.
- Relación de anisotropía: $\frac{s_z}{s_x} \approx 8.6\times - 9.6\times$.

Dado que los catéteres intersticiales de Utrecht se insertan con una inclinación angular de $15^\circ$ a $25^\circ$ respecto al eje cráneo-caudal (eje normal a los cortes axiales de RM), la incertidumbre física para discernir el punto terminal distal de la aguja está fuertemente dominada por la resolución a lo largo de la normal del corte.

### 11.2 Proyección Direccional Tridimensional sobre el Vector Tangente de la Punta
Para modelar rigurosamente el impacto de la resolución de la imagen sobre cada aguja individual, no se asume un valor escalar constante. Se calcula la **proyección elipsoidal del vóxel anisotrópico sobre el vector tangente unitario 3D** en la punta del catéter:

1. Se obtiene el vector tangente unitario en la punta $\hat{\mathbf{t}}_{\text{tip}} \in \mathbb{R}^3$ en coordenadas anatómicas de adquisición (IJK / vóxel space o RAS físico).
2. Se multiplica componente a componente por el vector de espaciado físico de vóxel $\mathbf{s} = (s_x, s_y, s_z)$:
   $$\mathbf{v}_{\text{proj}} = \mathbf{s} \odot \hat{\mathbf{t}}_{\text{tip}} = (s_x \hat{t}_x, s_y \hat{t}_y, s_z \hat{t}_z)$$
3. La incertidumbre física direccional $\sigma_{L, \text{slice}}$ viene dada por su norma euclídea:
   $$\sigma_{L, \text{slice}} = \|\mathbf{s} \odot \hat{\mathbf{t}}_{\text{tip}}\|_2 = \sqrt{(s_x \hat{t}_x)^2 + (s_y \hat{t}_y)^2 + (s_z \hat{t}_z)^2}$$

En los casos clínicos de Utrecht auditados:
- Para una aguja típica con ángulo de elevación de $20^\circ$ respecto a la normal del corte ($\hat{t}_z \approx 0.94$):
   $$\sigma_{L, \text{slice}} = \sqrt{(0.3125 \times 0.24)^2 + (0.3125 \times 0.24)^2 + (2.70 \times 0.94)^2} \approx 2.54\text{ mm}$$
Esto demuestra cuantitativamente que **más del 95% de la incertidumbre longitudinal en la localización de la punta proviene directamente del espesor de corte de la RM**.

### 11.3 Cota Inferior Bayesiana por Efecto de Volumen Parcial (PVE)
En la inferencia analítica MAP (Sección 6), la red convolucional predice una log-varianza $s_L = \log(\hat{\sigma}_{\text{net}}^2)$. Sin embargo, una red neuronal teóricamente sobreajustada podría predecir una varianza arbitrariamente pequeña ($\hat{\sigma}_{\text{net}} \to 0$), sobreponderando falsamente la imagen frente a la regla de inserción cuando el espesor de corte impide físicamente tal resolución.

Por la teoría de muestreo y cuantización uniforme, una señal continua muestreada en celdas de tamaño $\Delta z$ presenta un error de discretización uniforme en $[-\Delta z/2, +\Delta z/2]$, cuya varianza mínima irreducible es:
$$\sigma_{\text{PVE}}^2 = \frac{\sigma_{L, \text{slice}}^2}{12}$$

En el módulo `training/needle_models.py`, se aplica esta cota física de volumen parcial directamente sobre la verosimilitud de la red:
$$\hat{\sigma}_{\text{net, bounded}}^2 = \max\left( \hat{\sigma}_{\text{net}}^2, \, \frac{\sigma_{L, \text{slice}}^2}{12} \right)$$
Para un corte de $2.70\text{ mm}$, $\sigma_{\text{PVE}} \approx \frac{2.54}{\sqrt{12}} \approx 0.73\text{ mm}$. Ninguna predicción visual puede tener una certidumbre artificialmente superior al límite de Shannon/Nyquist impuesto por la adquisición.

### 11.4 Modulación en la Augmentación de Datos (`NeedleInsertionToolUncertaintyAugmentationd`)
En el proceso de entrenamiento, la dispersión estocástica fina alrededor de la punta ya no es una constante empírica arbitraria ($1.5\text{ mm}$), sino que se adapta dinámicamente al espesor de corte del caso cargado:
$$\sigma_{\text{fine}} = \max\left( 1.0\text{ mm}, \, \frac{\sigma_{L, \text{slice}}}{2} \right)$$
Para adquisiciones con cortes finos ($1.0\text{ mm}$), la dispersión se afina a $1.0\text{ mm}$; para cortes clínicos habituales ($2.7\text{ - }3.0\text{ mm}$), la perturbación alcanza $1.35\text{ - }1.50\text{ mm}$, enseñando a la red a no confiar en resoluciones sub-vóxel irreales.

### 11.5 Umbrales Dinámicos del Semáforo de QA en el Anotador
En el panel clínico de Slicer y `UtrechtAnnotator`, los umbrales de alerta del semáforo se recalculan automáticamente en función del espaciado $Z$ del volumen cargado:
$$\text{Umbral Verde} = \max(2.5\text{ mm}, \, 1.2 \cdot s_z)$$
$$\text{Umbral Ámbar} = \max(5.0\text{ mm}, \, 2.0 \cdot s_z)$$
De este modo:
- En cortes de $2.7\text{ mm}$: el semáforo considera óptimo $|\Delta L| \le 3.24\text{ mm}$ (aprox. 1.2 vóxeles de corte) y no genera falsas alarmas que fatiguen al usuario clínico.
- Si se adquiere una secuencia 3D isotrópica de $1.0\text{ mm}$: los umbrales se vuelven estrictos ($2.5\text{ mm}$ y $5.0\text{ mm}$).

### 11.6 Exportación de Metadatos en `dataset_exporter.py`
La función `compute_needle_directional_uncertainty(poly2_params, spacing_ras)` calcula este vector para los 10 canales y lo exporta en:
- `targets_geomstats.npz` $\to$ campo `needles_slice_uncertainty_mm` (forma `[10]`, `float32`).
- `annotation_se3.json` $\to$ claves individuales `"slice_uncertainty_mm"` en cada catéter.

---

## 12. Robustez ante Marcadores Acuosos (*Dummies*) Intracavitarios y Generalización en Transfer Learning

### 12.1 Fenómeno Físico y Riesgo de *Shortcut Learning*
En las exploraciones de RM ginecológica de Utrecht adquiridas clínicamente, es habitual introducir guías o marcadores plásticos con solución acuosa (*dummies*) en los canales intracavitarios (tubo intrauterino y ovoides).
- **Con dummies acuosas**: El canal interno presenta una señal fuertemente hiperintensa (blanca en T2) con contraste extremo ($	ext{val} pprox 1.0$) respecto al plástico circundante del aplicador ($	ext{val} < 0.1$).
- **Sin dummies (luz con aire)**: El lumen contiene aire, que no emite señal en RM y produce un vacío de señal oscuro idéntico al cuerpo del aplicador ($	ext{val} < 0.1$).

Si una red neuronal 3D se entrena exclusivamente con exploraciones que contienen dummies, desarrolla un **aprendizaje por atajo (*shortcut learning*)**: los filtros convolucionales se especializan en detectar las 3 líneas brillantes centrales en lugar de aprender el contorno anatómico del aplicador. Al inferir exploraciones futuras sin dummies, el modelo sufre una deriva sistemática longitudinal de varios milímetros (especialmente en el eje intrauterino $Z$ y avances de punta `TipIU`, `TipO1`, `TipO2`).

### 12.2 Borrado Sintético de Canales Intracavitarios (`RandomDummyChannelErasured`)
Para inmunizar a la red sin necesidad de repetir exploraciones en pacientes reales, se ha implementado la transformación física `RandomDummyChannelErasured` en [`training/transforms.py`](file:///c:/Users/25166122M/github/UtrechtTool/training/transforms.py):
1. Aprovecha las poses exactas en $SE(3)$ de los componentes intracavitarios (`IUT_SE3`, `OV1T_SE3`, `OV2T_SE3`).
2. Con probabilidad $p = 0.5$, genera un volumen de enmascaramiento tubular ($r = 2.2\text{ mm}$) a lo largo de las trayectorias de los 3 canales internos.
3. Sustituye la hiperintensidad de la dummy por ruido hipointenso realista de vacío de señal ($\mathcal{N}(\mu=0.04, \sigma=0.02)$ acotado a $[0.0, 0.12]$).
4. Actualiza automáticamente la etiqueta de la muestra a `has_dummies = 0.0`.

### 12.3 Condicionamiento Adaptativo FiLM y Predicción Auxiliar
En [`ApplicatorPoseRiemannianNet`](file:///c:/Users/25166122M/github/UtrechtTool/training/models.py):
- **Cabeza Auxiliar (`head_dummy`)**: Clasificador lineal denso que predice la presencia o ausencia de dummies a partir de las características convolucionales profundas: $\hat{y}_{\text{dummy}} = \operatorname{sigmoid}(\text{logit})$.
- **Modulación FiLM (Feature-wise Linear Modulation)**: Permite condicionar las características de la red mediante escalado y desplazamiento afín sin distorsionar la inicialización:
  $$\mathbf{h}_{\text{mod}} = \mathbf{h} \cdot (1 + \gamma(d)) + \beta(d)$$
  donde $d = \text{has\_dummies}$ (si lo proporciona el usuario) o $d = \hat{y}_{\text{dummy}}$ (si se ejecuta en modo ciego/automático).
  Los pesos de $\gamma$ y $\beta$ se inicializan a cero, garantizando conservación estricta de identidad al inicio del entrenamiento.

### 12.4 Pérdida Multitarea con Regularización BCE
En [`ApplicatorPoseMultiTaskLoss`](file:///c:/Users/25166122M/github/UtrechtTool/training/losses.py):
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{pose}} + w_{\text{dummy}} \cdot \mathcal{L}_{\text{BCE}}(\text{pred\_logit}, \text{target\_dummy})$$
con $w_{\text{dummy}} = 0.1$. Esta regularización fuerza al espacio latente a desacoplar el contraste del marcador de la geometría volumétrica del aplicador.

### 12.5 Trazabilidad y Selección en la Interfaz de Usuario
- **Exportación de Datos**: [`dataset_exporter.py`](file:///c:/Users/25166122M/github/UtrechtTool/UtrechtTool/dataset_exporter.py) almacena el metadato `"has_dummies"` (booleano en `annotation_se3.json` y tensor float32 en `targets_geomstats.npz`).
- **Interfaz 3D Slicer / Annotator**: Se incorpora el checkbox *"Exploración con dummies acuosas"* (marcado por defecto para Utrecht Elekta) en el panel de exportación.

### 12.6 Directrices para Transfer Learning a Otros Aplicadores
1. **Backbone 3D y Pose Global $SE(3)$**: Se transfieren directamente con tasas de aprendizaje reducidas ($10^{-5}$), beneficiándose del aprendizaje anatómico pélvico común.
2. **Cabezas Cinemáticas**: Se reemplazan las capas lineales de salida según los grados de libertad del nuevo aplicador (e.g., traslación lateral en Geneva o acoplamiento planar en Vienna/Anillo).
3. **Reconstrucción de Agujas (`NeedleTrajectoryNet`)**: Es 100% transferible y universal, ya que opera en coordenadas locales normalizadas del conector sin verse afectada por el lumen intracavitario.

