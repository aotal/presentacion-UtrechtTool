# Manual Técnico y Fundamentos: UtrechtTool

> [!NOTE]
> Para la guía de usuario paso a paso orientada al flujo clínico de trabajo en quirófano y planificación dosimétrica, consulte el **[Manual de Instrucciones de Usuario](MANUAL_DE_INSTRUCCIONES.md)**.

## 1. Introducción y Contexto Clínico

La braquiterapia ginecológica guiada por imagen 3D (IGBT - *Image-Guided Brachytherapy*), respaldada por las recomendaciones internacionales de GEC-ESTRO y la ICRU Report 89, constituye el estándar de referencia en el tratamiento con radioterapia del cáncer de cérvix localmente avanzado.

En tumores con extensión parametrial o asimetría anatómica, el tratamiento intracavitario estándar (tándem uterino + ovoides/anillo) a menudo no alcanza a cubrir adecuadamente el volumen blanco clínico de alto riesgo (HR-CTV) sin sobrepasar los límites de tolerancia de los órganos de riesgo (recto, vejiga, sigmoide e intestino). Para estos escenarios, la técnica **intracavitaria/intersticial combinada (IC/IS)** permite insertar agujas intersticiales a través de los propios ovoides para conformar la dosis con alta precisión.

El **aplicador Utrecht** (desarrollado conjuntamente por el Centro Médico Universitario de Utrecht y producido comercialmente por Nucletron / Elekta) consta de:
1. Una **sonda intrauterina (tándem o IU)** de titanio de diámetro $4\text{ mm}$ o $6\text{ mm}$ con curvaturas fijas de $15^\circ$, $30^\circ$ o $45^\circ$.
2. Dos **ovoides intersticiales** (derecho e izquierdo) de diámetros $15\text{ mm}$, $20\text{ mm}$, $25\text{ mm}$ o $30\text{ mm}$. Los de $15\text{ mm}$ disponen de 3 canales para agujas intersticiales, y los de $20$, $25$ y $30\text{ mm}$ disponen de 5 canales cada uno.
3. Un **mecanismo de soporte y fijación** que mantiene los tubos de los ovoides y el tándem unidos mediante abrazaderas y bisagras.

### El reto de la reconstrucción en Resonancia Magnética (RM)
En imágenes de RM (secuencias ponderadas en T2), los aplicadores de titanio y plástico aparecen como vacíos de señal (artefacto hipointenso negro). Trazar manualmente el interior de cada canal y la punta de las agujas introduce incertidumbres inter-observador de hasta $2\text{–}5\text{ mm}$, lo cual tiene un impacto dosimétrico crítico en braquiterapia de alta tasa de dosis (HDR) con Iridio-192 ($^{192}\text{Ir}$).

**UtrechtTool** resuelve este problema implementando un **registro basado en modelos geométricos de librería (TPS Oncentra)**: en lugar de dibujar los canales en el aire, se registra la geometría tridimensional sólida del aplicador a partir de unos pocos puntos de referencia, deduciendo automáticamente la posición de todos los canales de irradiación y las posiciones de parada (*dwell positions*).

---

## 2. Fundamentos Físico-Cinemáticos del Aplicador

El aplicador Utrecht se modela como un **sistema multi-cuerpo cinemático articulado**:

```
                 +-----------------------+
                 | Part_Support (189722) |
                 +-----------+-----------+
                             |
         +-------------------+-------------------+
         | (IUBRAKES)        | (OVOID1FIX, y)    | (OVOID2FIX, y)
         v                   v                   v
   +-----------+       +-----------+       +-----------+
   | Support_IU|       | Tube_O1   |       | Tube_O2   |
   +-----+-----+       +-----+-----+       +-----+-----+
         | (IUFIX)           | (OVOIDRI)         | (OVOIDLE)
         v                   v                   v
   +-----------+       +-----------+       +-----------+
   | Sonda IU  |       | Ovoid_R   |       | Ovoid_L   |
   +-----------+       +-----+-----+       +-----+-----+
                             |                   |
                             v                   v
                       Agujas (1-5)        Agujas (1-5)
```

### Definición de conectores y transformaciones
Cada pieza del aplicador tiene definidos en la librería de Oncentra (`UtrechtConfiguration.json`) uno o varios conectores. Un conector especifica una terna ortonormal $(\vec{x}, \vec{y}, \vec{z})$ y un centro $\vec{c}$:
$$\vec{y} = \text{axisDirection}, \quad \vec{z} = \text{referenceDirection}, \quad \vec{x} = \vec{y} \times \vec{z}, \quad \vec{t} = \text{centerPoint}$$

La transformación rígida asociada a un conector $A$ es:
$$T_A = \begin{pmatrix} R_A & \vec{t}_A \\ \vec{0}^T & 1 \end{pmatrix} \in \text{SE}(3), \quad R_A = \begin{pmatrix} \vec{x} & \vec{y} & \vec{z} \end{pmatrix}$$

El ensamblaje entre una pieza superior (*Up*) y una pieza inferior (*Down*) unidas por un conector $C$ se calcula como:
$$T_{Up \to Down} = T_{Up, C} \cdot T_{Down, C}^{-1}$$

### Grados de libertad físicos
* **Bisagra de los ovoides**: Los conectores `OVOID1FIX` y `OVOID2FIX` en `Part_Support` tienen como eje $\vec{u} = (0, 1, 0)^T$ (eje Y del soporte). Los centros de giro están en $(0, 11.75, 0)$ y $(0, 16.25, 0)$, ambos sobre el eje Y. Por tanto, un giro de ángulo $\theta$ alrededor de la bisagra equivale a una rotación pura $R_y(\theta)$ sin traslación añadida en el sistema de coordenadas del soporte.
* **Freno y guía de la sonda intrauterina (`IUBRAKES` + `IUFIX`)**: La sonda se acopla al soporte mediante un modelo cilíndrico de **2 GDL** conjugado en el marco del conector `IUFIX` —deslizamiento longitudinal $d$ (`slide_mm`) y giro axial $\alpha$ (`roll_deg`) alrededor del eje exacto del vástago recto (crítico en sondas de $\varnothing 4\text{ mm}$, donde `IUFIX` y el vástago están en $y = -45.031\text{ mm}$ y no en el origen)— más un **micro-ajuste sagital opcional y acotado** (`pitch_delta_deg` $\in [-5^\circ, +5^\circ]$) en `IUBRAKES` $(0, -2.25, 0)$ sobre la curva oficial `poseDictionary` de Elekta (`110270-20.rule.xml`) para absorber holgura mecánica y flexión elástica (`iu_kinematics.py`). Al ajustar contra curvas digitalizadas en RM (`FitIUConstrained`), se ancla suavemente el primer punto a `TipPosition` (`tip_offset_mm = compute_iu_tip_offset_mm(iu_part)` $\approx 5.0\text{ mm}$, `tip_weight = 0.05`) para evitar desplazar la sonda caudalmente cuando el usuario comienza a marcar en el primer *dummy* visible en lugar del extremo CAD `Channel[0]`.

---

## 3. Fundamentos Matemáticos y Algoritmos

### 3.1 Proyección Planar de Curvas Experimentales (`flattenCurve`)
Los tubos de los ovoides y las sondas tienen rigidez suficiente para que su trayectoria en el espacio sea prácticamente plana. Cuando el usuario digitaliza puntos de control sobre cortes tomográficos de RM, el grosor de corte y el movimiento del paciente introducen ruido fuera del plano.

Sea $P = \{\vec{p}_i\}_{i=1}^N \subset \mathbb{R}^3$ la nube de puntos experimental con centroide $\vec{\mu} = \frac{1}{N}\sum \vec{p}_i$. Calculamos la matriz de covarianza o la matriz centrada $X = [(\vec{p}_1 - \vec{\mu}) \dots (\vec{p}_N - \vec{\mu})]^T$ y su descomposición SVD:
$$X = U \Sigma V^T$$
Las filas de $V^T$ representan los ejes principales de dispersión. El tercer vector singular $\vec{v}_3$ es la normal al plano de mejor ajuste. Tras corregir la paridad de reflexión ($\det(V) > 0$), se rotan los puntos al plano principal, se anula su coordenada perpendicular $z'=0$, y se devuelve la curva suavizada proyectada.

### 3.2 Splines Paramétricos e ICP Rígido (`matchTube`)
Para contrastar el modelo teórico continuo contra la curva experimental:
1. El canal teórico se interpola con splines cúbicos cardinales $\vec{C}(s) = (X(s), Y(s), Z(s))$.
2. Se extrae un segmento continuo de longitud igual a la curva experimental desplazado según el *offset* de punta (`TipO1`, `TipO2`).
3. Se genera un cilindro volumétrico (`vtkTubeFilter`) con radio igual al radio externo del aplicador.
4. Se ejecuta un registro por puntos más cercanos iterativos (ICP rígido) minimizando la distancia cuadrática:
   $$\min_{R \in \text{SO}(3), \vec{t} \in \mathbb{R}^3} \sum_{i=1}^M \| R \vec{a}_i + \vec{t} - \vec{b}_i \|^2$$

### 3.3 Promedio de Transformaciones en $\text{SE}(3)$ y $\text{SO}(3)$ (`PlacementMean`)
Dadas $K$ transformaciones rígidas $T_k = (R_k, \vec{t}_k)$:
* **Rotación**: Se representan las rotaciones como cuaterniones unitarios $q_k = (v_{k,x}, v_{k,y}, v_{k,z}, w_k)^T \in \mathbb{S}^3$. Para evitar la ambigüedad de doble recubrimiento $q \equiv -q$, se alinea el signo de cada cuaternión respecto al primero:
  $$\tilde{q}_k = \operatorname{sign}(q_k \cdot q_1) \, q_k$$
  La media de Markley corresponde al autovector asociado al autovalor máximo de la matriz de momentos:
  $$M = \sum_{k=1}^K \tilde{q}_k \tilde{q}_k^T = Q^T Q, \quad M \vec{v}_{\max} = \lambda_{\max} \vec{v}_{\max}$$
  Implementado de forma numéricamente estable con `scipy.linalg.eigh`.
* **Traslación**: Promedio euclídeo de los vectores de traslación $\vec{t}_{\text{mean}} = \frac{1}{K}\sum \vec{t}_k$.

### 3.4 Solución Analítica Óptima del Soporte y Ángulo de Bisagra (`ComputeOptimalSupportAndAngles`)
Cuando se registran independientemente el tubo derecho $P_{O1}$ y el izquierdo $P_{O2}$:
$$S_1 = P_{O1} \cdot \text{Pl}_1^{-1}, \qquad S_2 = P_{O2} \cdot \text{Pl}_2^{-1}$$
donde $\text{Pl}_1, \text{Pl}_2$ son los conectores a ángulo $0^\circ$. Si los tubos están abiertos con ángulos desconocidos $\theta_1, \theta_2$ alrededor del eje unitario de bisagra $\vec{u} = (0, 1, 0)^T$:

1. La rotación relativa entre ambas estimaciones es $M = R_1^{-1} R_2 \in \text{SO}(3)$.
2. La proyección geodésica de $M$ sobre el subgrupo uniparamétrico $\{ R_{\vec{u}}(\phi) \mid \phi \in [-\pi, \pi) \}$ maximiza la traza $\operatorname{Tr}(M^T R_{\vec{u}}(\phi))$. Escribiendo el cuaternión unitario de $M$ como $q_M = (\vec{v}_M, w_M)$, el ángulo relativo óptimo es:
   $$\Delta\theta^* = 2 \operatorname{atan2}(\vec{v}_M \cdot \vec{u}, \; w_M)$$
3. Se alinean ambas estimaciones rotando simétricamente $\pm \frac{1}{2}\Delta\theta^*$:
   $$\tilde{R}_1 = R_1 R_{\vec{u}}(+\tfrac{1}{2}\Delta\theta^*), \qquad \tilde{R}_2 = R_2 R_{\vec{u}}(-\tfrac{1}{2}\Delta\theta^*)$$
4. La orientación media del soporte es el punto medio geodésico en $\text{SO}(3)$:
   $$R_{\text{mean}} = \tilde{R}_1 \left( \tilde{R}_1^{-1} \tilde{R}_2 \right)^{1/2}$$
5. **Eliminación del brazo de palanca**: La traslación no se promedia en el origen $(0,0,0)$ (que amplifica errores angulares por la distancia al aplicador), sino en el centro físico de las bisagras $\vec{p}_{\text{pivot}} = \frac{1}{2}(\vec{c}_{\text{OVOID1FIX}} + \vec{c}_{\text{OVOID2FIX}})$:
   $$\vec{t}_{\text{mean}} = \frac{1}{2}\left( S_1 \vec{p}_{\text{pivot}} + S_2 \vec{p}_{\text{pivot}} \right) - R_{\text{mean}} \vec{p}_{\text{pivot}}$$
6. El ángulo individual óptimo de cada tubo se extrae proyectando $R_{\text{mean}}^{-1} R_i$ sobre $\vec{u}$.

### 3.4.1 Modelo Cinemático Desacoplado de los Ovoides (`UpdateOvoid1`, `UpdateOvoid2`)
En el aplicador Utrecht físico, la posición del conjunto ovoide-tubo respecto al catéter digitalizado en RM/TC presenta dos grados de ajuste manuales que deben permanecer estrictamente desacoplados:
1. **Posición de punta a lo largo del catéter (`Tip position ovoid`, $s_i \in [0, 25]\text{ mm}$)**:
   * Determina la abscisa curvilínea (longitud de arco) donde comienza la correspondencia con la digitalización experimental mediante `GetSubSet_Continous(splineTeo, O_exp, TipO)`.
   * El registro ICP acopla el canal curvado teórico del tubo exactamente sobre los puntos marcados en la imagen del paciente.
   * **Restricción anatómica de lumen curvo**: Al modificar este control, el ovoide se desliza con suavidad **siguiendo la curvatura intrínseca del catéter** (no mediante traslaciones lineales arbitrarias en 3D), garantizando que el modelo del ovoide permanezca rigurosamente coaxial con la luz del catéter en los fondos de saco vaginales.
2. **Ángulo de apertura del canal (`Angle of channel`, $\theta_i = \text{passAngle} \cdot \text{AngleO}_i$)**:
   * Modifica la rotación del tubo respecto al soporte en torno al eje de bisagra físico $\vec{u} = (0, 1, 0)^\top$ (`OVOID1FIX` o `OVOID2FIX`).
   * La curva teórica rotada por `TurnAxeAngle` se evalúa manteniendo constante el parámetro de punta $s_i$ acumulado y se reajusta sobre el catéter experimental.
   * **Desacoplamiento e Invarianza**: Modificar el ángulo **no resetea** ni hace que el ovoide salte a la pose inicial de la optimización (eliminando el fallo histórico de forzado a `OMean`). Del mismo modo, variar la posición de punta no altera la angulación elegida.
3. **Preservación durante la optimización analítica (`PositionOvoids`)**:
   * Cuando el usuario pulsa **Calculate**, el algoritmo en $\text{SE}(3)/\text{SO}(3)$ calcula analíticamente la pose media óptima del soporte $T_{\text{support}}$ y los ángulos óptimos individuales $\theta_1, \theta_2$.
   * Actualiza los valores angulares en los sliders de la interfaz y reejecuta `UpdateOvoid1` y `UpdateOvoid2` manteniendo intacto el avance de punta $s_i$ seleccionado por el facultativo.

### 3.5 Reconstrucción de Agujas Intersticiales (`NeedleLength`, `fit_planar_needle_deg2` y `AddNeedleChannel`)
1. **Punto de anclaje inicial**: El primer punto de la aguja está rígidamente fijado en el conector del ovoide $N_{1T} = T_{\text{Ovoid}} \cdot N_1 \in \text{SE}(3)$. En el sistema de coordenadas local del conector, el orificio de salida es exactamente el origen $(0, 0, 0)$ y el eje del canal perforado dentro del ovoide apunta hacia $+Z = (0, 0, 1)$.
2. **Determinación analítica del plano de flexión (SVD 2D con fijación canónica de signo)**:
   * Las agujas intersticiales plásticas (ProGuide 6F) flectan de forma contenida en un único plano vertical que contiene al eje $Z$ del conector.
   * A partir de los puntos marcados en RM con $z_i > 0$, se extrae su matriz de dispersión transversal $P_{xy} \in \mathbb{R}^{N \times 2}$.
   * El primer vector singular derecho $\vec{v}_1 = (v_x, v_y)^\top$ de la descomposición SVD de $P_{xy}$ proporciona de forma analítica en forma cerrada (sin optimizadores numéricos) la dirección del plano de flexión.
   * **Convenio canónico de signo**: Para evitar la ambigüedad periódica $(\phi, a) \equiv (\phi+\pi, -a)$, se comprueba la proyección de la punta de la aguja $\vec{p}_{\text{tip}} \cdot \vec{v}_1$. Si es negativa, se invierte $\vec{v}_1 = -\vec{v}_1$, garantizando que la deflexión transversal en la punta sea estrictamente positiva. El ángulo azimutal del plano de flexión es:
     $$\phi = \operatorname{atan2}(v_y, v_x) \in (-\pi, \pi]$$
3. **Condición de Salida Tangencial Rígida (Empotramiento Cantilever en Orificio)**:
   * Físicamente, el canal perforado en el cuerpo rígido del ovoide Utrecht tiene una profundidad de entre $6$ y $10\text{ mm}$. La aguja plástica sale guiada a través de este conducto tubular rígido, lo que impone una **condición de frontera de empotramiento**:
     $$\left.\frac{dx'}{dz'}\right|_{z'=0} = 0 \implies a_1 = 0$$
   * Esta restricción elimina quiebros artificiales en la raíz y asegura una transición suave y continua hacia el tejido.
   * **Ajuste por mínimos cuadrados de 1 parámetro**: Al imponer $a_1 = 0$, la curva cuadrática se reduce a $x'(z') = a_2 (z')^2$. El parámetro de curvatura $a_2$ se resuelve analíticamente de forma exacta mediante:
     $$a_2 = \frac{\sum_{i=1}^m (z_i')^2 x_i'}{\sum_{i=1}^m (z_i')^4}$$
     Con esta formulación, **un único punto de control marcado por el usuario en el tejido** (por ejemplo, la punta hipointensa de la aguja) basta para determinar unívocamente toda la trayectoria 3D de la aguja.
   * Si la tangencia está desactivada (`enforce_tangency=False`), se ajusta el modelo libre $x'(z') = a_2 (z')^2 + a_1 z'$ mediante mínimos cuadrados de 2 parámetros:
     $$\begin{pmatrix} (z_1')^2 & z_1' \\ \vdots & \vdots \\ (z_m')^2 & z_m' \end{pmatrix} \begin{pmatrix} a_2 \\ a_1 \end{pmatrix} \approx \begin{pmatrix} x_1' \\ \vdots \\ x_m' \end{pmatrix}$$
4. **Cálculo analítico en forma cerrada de la longitud de arco e inversión por Newton-Raphson**:
   * Dado que la derivada es lineal ($dx'/dz' = 2a_2 z' + a_1$), la integral de longitud de arco tiene primitiva analítica exacta:
     $$L(z_{\text{end}}) = \int_0^{z_{\text{end}}} \sqrt{1 + (2 a_2 z + a_1)^2} \, dz = \frac{F(2 a_2 z_{\text{end}} + a_1) - F(a_1)}{4 a_2}$$
     donde $F(u) = \frac{1}{2}\left( u \sqrt{1 + u^2} + \operatorname{arcsinh}(u) \right)$ (con $L(z_{\text{end}}) = z_{\text{end}}\sqrt{1 + a_1^2}$ en el límite recto $a_2 \to 0$).
   * Conociendo la longitud física insertada $L$, la coordenada axial final $z_{\text{end}}$ se obtiene mediante el método de Newton-Raphson con derivada exacta $dL/dz = \sqrt{1 + (2 a_2 z + a_1)^2} \ge 1$, convergiendo en 2 a 4 iteraciones a precisión de máquina ($< 10^{-12}\text{ mm}$).
5. **Métricas de Control de Calidad en Tiempo Real (QA)**:
   * **Radio de curvatura mínimo $R_{\min}$**: Se evalúa analíticamente en el intervalo $z' \in [0, z_{\text{end}}]$:
     $$R(z') = \frac{\left(1 + (2 a_2 z' + a_1)^2\right)^{3/2}}{2 |a_2|}, \qquad R_{\min} = \min \{R(0), R(z_{\text{end}})\}$$
     Si $R_{\min} \ge 25\text{ mm}$, la curvatura es **Óptima** (verde, sin riesgo de kink o atasco de la fuente de $^{192}\text{Ir}$). Si $15\text{ mm} \le R_{\min} < 25\text{ mm}$, es **Aceptable** (ámbar). Si $R_{\min} < 15\text{ mm}$, emite aviso de **Alta Curvatura** (rojo).
   * **Error residual $\text{RMSE}$**: Desviación cuadrática media de los puntos marcados por el usuario respecto a la curva planar ajustada:
     $$\text{RMSE} = \sqrt{\frac{1}{m} \sum_{i=1}^m \left(x_i' - (a_2 (z_i')^2 + a_1 z_i')\right)^2}$$
6. **Alineación Geométrica de Vistas MPR Tri-Axial Sincronizada (`alignViewsToNeedle`)**:
   A partir de la transformación del conector de la aguja en RAS ($N_{1T} = T_{\text{ovoid}} \cdot N_1$), se extrae la tríada ortonormal canónica formada por:
   * $\vec{v}_z$: Eje axial longitudinal del canal de salida de la aguja (inclinado nominalmente $15^\circ$ en el plano sagital del ovoide).
   * $\vec{v}_x$: Vector normal al plano sagital de emergencia de la aguja (eje lateral/coronal).
   * $\vec{v}_y$: Vector ortogonal contenido en el plano de emergencia ($\vec{v}_y = \vec{v}_z \times \vec{v}_x$).

   3D Slicer reconfigura simultáneamente los 3 visores anatómicos en modo `Reformat` (`SetOrientationToReformat`) con centrado automático (`JumpSliceByCentering`) y ajuste de zoom (`fitSliceToBackground`):
   * **Visor Rojo (Longitudinal Principal / In-Plane)**:
     * Normal: $\vec{N}_{\text{Red}} = \vec{v}_x$, Transversal: $\vec{T}_{\text{Red}} = \vec{v}_z$, Centro: $\vec{p}_{\text{mid}} = \vec{p}_0 + \frac{L}{2}\vec{v}_z$.
     * En esta vista, **la aguja completa desde el orificio de salida $\vec{p}_0$ hasta la punta distal yace íntegramente contenida en el plano de visualización**, permitiendo seguir el vacío de señal hipointenso en la RM de forma ininterrumpida.
   * **Visor Verde (Longitudinal Ortogonal)**:
     * Normal: $\vec{N}_{\text{Green}} = \vec{v}_y$, Transversal: $\vec{T}_{\text{Green}} = \vec{v}_z$, Centro: $\vec{p}_{\text{mid}}$.
     * Permite inspeccionar deflexiones laterales o curvaturas fuera del plano principal.
   * **Visor Amarillo (Sección Transversal Axial / Cross-Section)**:
     * Normal: $\vec{N}_{\text{Yellow}} = \vec{v}_z$, Transversal: $\vec{T}_{\text{Yellow}} = \vec{v}_x$, Centro: $\vec{p}_0$.
     * Muestra la sección circular perpendicular de la aguja como un punto hipointenso en la retícula central, facilitando la verificación precisa del orificio de salida y de la punta.
7. **Posiciones de parada (Dwell positions)**:
   * Las posiciones de parada se distribuyen cada $\Delta s = 2.5\text{ mm}$ a lo largo de la curva de longitud de arco real.
   * La primera parada se ubica a un *tip offset* de $6.0\text{ mm}$ desde la punta cónica física de la aguja.

### 3.6 Transformación de Coordenadas: 3D Slicer (RAS) a DICOM (LPS)
3D Slicer utiliza internamente el sistema de coordenadas **RAS** (Right, Anterior, Superior).
El estándar médico DICOM y los sistemas de planificación (TPS Oncentra) utilizan el sistema **LPS** (Left, Posterior, Superior).
La conversión para cada punto de parada $\vec{p} = (x, y, z)^T$ es:
$$x_{\text{LPS}} = -x_{\text{RAS}}, \qquad y_{\text{LPS}} = -y_{\text{RAS}}, \qquad z_{\text{LPS}} = +z_{\text{RAS}}$$

---

## 4. Estructura del DICOM RTPLAN Generado

El módulo exporta un objeto DICOM estándar conforme a la norma *RT Plan Storage SOP Class* (`1.2.840.10008.5.1.4.1.1.481.5`), compatible con Oncentra Brachy:

* **Metadatos y trazabilidad**:
  * Hereda `PatientID`, `PatientName`, `StudyInstanceUID`, `FrameOfReferenceUID` del estudio de RM.
  * Genera un nuevo `SOPInstanceUID` y `SeriesInstanceUID` con prefijo institucional `1.3.6.1.4.1.2452.6.`.
  * `ReferencedStructureSetSequence`: Vinculado al `RTSTRUCT` del paciente si existe en el directorio.
* **Fuente y máquina**:
  * Unidad: `microSelectron-HDR v2` (`mHDR v2c`).
  * Isótopo: `Ir-192`, semiperíodo $73.81\text{ días}$.
* **Canales (`ChannelSequence`)**:
  * Canal 1: Ovoide 1 (longitud $1500\text{ mm}$, paso $2.5\text{ mm}$).
  * Canal 2: Ovoide 2 (longitud $1500\text{ mm}$, paso $2.5\text{ mm}$).
  * Canal 3: Sonda intrauterina (longitud $1500\text{ mm}$, paso $2.5\text{ mm}$).
  * Canales 4+: Agujas intersticiales activas (longitud $1290\text{ mm}$, paso $2.5\text{ mm}$).
* **Puntos de control (`BrachyControlPointSequence`)**:
  * Cada posición de parada genera **dos puntos de control pareados** (índices $2i$ y $2i+1$) con idénticas coordenadas 3D para definir una parada fija escalonada (*stepwise dwell time*).
  * `TotalReferenceAirKerma`: Producto de la tasa de kerma en aire de referencia por la suma de tiempos de parada.

---

## 5. Requisitos de Instalación

### Requisitos de software
1. **3D Slicer**: Versión **5.6.x**, **5.7.x**, **5.8.x** o **5.13 (Preview Release)** instalada en el sistema.
2. **Entorno Python**: Python 3.9 a 3.13 (incluido automáticamente dentro de la instalación de 3D Slicer).
3. **Paquetes requeridos** (incluidos por defecto en Slicer):
   * `numpy` ($\ge 1.20$)
   * `scipy` ($\ge 1.7$)
   * `pydicom` ($\ge 2.2$)
   * `vtk` ($\ge 9.0$)

### Procedimiento de Instalación en 3D Slicer
1. Clonar o descargar este repositorio en el equipo:
   ```bash
   git clone https://github.com/tu-usuario/UtrechtTool.git
   ```
2. Abrir **3D Slicer**.
3. En el menú superior, acceder a:
   $$\text{Edit} \;\to\; \text{Application Settings} \;\to\; \text{Modules}$$
4. En el panel lateral, localizar la sección **Additional module paths**.
5. Pulsar el botón **Add** y seleccionar la carpeta interna `UtrechtTool` (la que contiene el archivo `UtrechtTool.py` y la carpeta `Resources`).
6. Pulsar **OK** y reiniciar 3D Slicer cuando el programa lo solicite.
7. Una vez reiniciado, el módulo estará disponible en el selector de módulos bajo la categoría:
   $$\text{Modules} \;\to\; \text{Registration} \;\to\; \text{Utrecht Applicator Tool}$$

---

## 6. Guía de Usuario Paso a Paso (Flujo Clínico)

> **🎥 Vídeo de demostración completo**: Puedes consultar el flujo completo sobre un caso real (ovoides de $20\text{ mm}$, sonda intrauterina de $\varnothing 4\text{ mm}$ y $15^\circ$, y 6 agujas intersticiales `N1R–N3R` / `N1L–N3L` insertadas a $35\text{ mm}$) en el siguiente vídeo:
> * [**Complete Utrecht applicator reconstruction (YouTube)**](https://youtu.be/kv827vIsAZM)

### Paso 1: Carga de Datos en 3D Slicer
1. Arrastrar y soltar la carpeta DICOM del paciente o cargarla desde el *DICOM Browser* de Slicer (serie RM T2 volumétrica o multicorte y el fichero `RTSTRUCT` con los órganos de riesgo).
2. Verificar que el volumen aparece visible en las vistas axial, sagital y coronal.

### Paso 2: Trazado de las 3 Curvas Principales
En el módulo **Markups** de 3D Slicer, crear 3 nodos de tipo curva (`Open Curve`):
1. **Curva 1 (O1)**: Seguir la traza del tubo del ovoide derecho desde la base hasta la punta en el ovoide.
2. **Curva 2 (O2)**: Seguir la traza del tubo del ovoide izquierdo.
3. **Curva 3 (IU)**: Seguir la traza de la sonda intrauterina desde el orificio cervical hasta el fondo uterino.
*(Nota: No es necesario una digitalización exhaustiva; basta con marcar entre 6 y 12 puntos limpios sobre el vacío de señal del catéter)*.

### Paso 3: Configuración del Aplicador y Primer Registro
1. Abrir el módulo **Utrecht Applicator Tool**.
2. En **Aplicator Configuration**:
   * Seleccionar el modelo de tubo intrauterino (ej. *Intrauterine tube, d = 6 mm, 30°*).
   * Seleccionar el ovoide derecho (ej. *Interstitial right ovoid 20 mm*).
   * Seleccionar el ovoide izquierdo (ej. *Interstitial left ovoid 20 mm*).
3. En **Reconstructed channels**:
   * Asignar la curva del tubo 1 en `Ovoid tube 1`.
   * Asignar la curva del tubo 2 en `Ovoid tube 2`.
   * Asignar la curva del tándem en `IU tube`.
4. El botón **Apply** se habilitará automáticamente. Pulsar **Apply**:
   * La herramienta aplanará las curvas, reconstruirá las mallas 3D del aplicador y realizará el primer registro rígido ICP, posicionando los modelos 3D sobre la RM.

### Paso 4: Refinamiento del Registro (Improve the registration)
1. Inspeccionar en las vistas 2D y 3D la superposición de las mallas respecto al vacío de señal en la RM.
2. Si es necesario, ajustar los sliders de posición de punta (`Tip position ovoid 1`, `Tip position ovoid 2`, `Tip position IU`) y ángulo (`Angle of channel 1`, `Angle of channel 2`).
3. Pulsar el botón **Calculate**:
   * Ejecuta el cálculo analítico $\text{SE}(3)$, encuentra los ángulos óptimos de apertura en las bisagras, promedia la posición del soporte eliminando el brazo de palanca y actualiza la posición del conjunto y la sonda IU.

### Paso 5: Reconstrucción de Agujas Intersticiales
1. Desplegar **Needles in Ovoid 1** o **Needles in Ovoid 2**.
2. Marcar el *checkbox* de cada aguja insertada (ej. `Select needle 1 in ovoid 1`):
   * Se creará automáticamente un nodo curva cuyo **primer punto estará rígidamente fijado en el agujero de salida del ovoide**.
3. En las vistas de RM de Slicer, añadir 3 o 4 puntos a la curva siguiendo el trayecto hipointenso de la aguja hacia el tejido.
4. Ajustar el slider `Length of the needle` a la longitud insertada leída en la regla milimetrada del aplicador durante la colocación (ej. $35\text{ mm}$).
5. Pulsar **Create needles**:
   * Se genera la malla cilíndrica 3D con punta cónica y los puntos fiduciales de parada de la fuente cada $2.5\text{ mm}$ con $6\text{ mm}$ de *offset* de punta.

### Paso 6: Exportación del RTPlan
1. Pulsar **Export RTPlan**.
2. Seleccionar la ruta y el nombre del fichero (ej. `RTPlan_Utrecht.dcm`).
3. Importar el fichero DICOM resultante en el planificador **Oncentra Brachy** para proceder a la activación de paradas y optimización dosimétrica.

---

## 7. Estructura DICOM RTPLAN y Bloque Privado de Oncentra Brachy

### 7.1. Compatibilidad Estándar DICOM RTPLAN (Catéteres y Posiciones de Parada)
El método `createdicom()` genera un archivo DICOM `RTPLAN` (`SOPClassUID = 1.2.840.10008.5.1.4.1.1.481.5`) partiendo de la plantilla `RPPlantilla.dcm` y sincronizando los metadatos del estudio (`StudyInstanceUID`, `FrameOfReferenceUID`, datos demográficos del paciente) y del conjunto de estructuras (`ReferencedStructureSetSequence`).

Para garantizar compatibilidad estricta con el parser DICOM de **Oncentra Brachy (`OTP V4.5.3.30`)**:
1. **Generación de UIDs (`UIDgenerator`)**: Cumple la norma DICOM PS3.5 Sección 9.1 evitando ceros a la izquierda en cualquiera de los sub-bloques separados por punto y manteniendo una longitud $\le 64$ caracteres.
2. **Coherencia del estado de aprobación (`ApprovalStatus = 'UNAPPROVED'`)**: Elimina automáticamente las etiquetas condicionales Tipo 2C `ReviewDate` `(300E,0004)`, `ReviewTime` `(300E,0005)` y `ReviewerName` `(300E,0008)` procedentes de la plantilla.
3. **Dosis de prescripción en `FractionGroupSequence`**: Incluye `BrachyApplicationSetupDose` `(300A,00A4)` en `ReferencedBrachyApplicationSetupSequence[0]`.
4. **Secuencia de canales (`ChannelSequence`)**:
   * Cada canal ($1, 2, \dots, N$) incluye un número par de puntos de control en `BrachyControlPointSequence` (pares entrada/salida por cada posición de parada con paso `2.5 mm`).
   * Las coordenadas 3D se transforman de **RAS** (3D Slicer) a **LPS** (DICOM):
     $$(x_{\text{LPS}},\, y_{\text{LPS}},\, z_{\text{LPS}}) = (-x_{\text{RAS}},\, -y_{\text{RAS}},\, z_{\text{RAS}})$$
   * `TransferTubeLength` `(300A,02A4)` se exporta vacío (`None`), idéntico al formato nativo de Oncentra.

### 7.2. Investigación del Bloque Privado `(300B,10xx)` (Oncentra Applicator Library)
Cuando un plan se crea utilizando la **Applicator Library** interna de Oncentra Brachy, el planificador añade etiquetas privadas bajo el creador `NUCLETRON` en el grupo `0x300B`:

#### A. Etiquetas privadas en `ApplicationSetupSequence[0]`
| Tag | VR | Contenido en `plan.dcm` | Significado en Oncentra Brachy |
| :--- | :---: | :--- | :--- |
| `(300B,0010)` | `LO` | `'NUCLETRON'` | Private Creator ID |
| `(300B,1002)` | `CS` | `'TRUE'` | Indicador de uso de *Applicator Library* |
| `(300B,1009)` | `DS` | `'4'` | Versión del esquema de modelado de aplicador |
| `(300B,100D)` | `UN`/`OB` | `bytes[319582]` | Archivo **XML UTF-16 comprimido con GZIP** (~976 KB descomprimido) |
| `(300B,100F)` | `LO` | `'Utrecht IU4 recta O20 N35'` | Etiqueta de configuración del aplicador (`label`) |
| `(300B,1010)` | `LO` | `'Utrecht LaFe Ovoid 20 mm'` | Nombre de la plantilla clínica guardada en el hospital |
| `(300B,1011)` | `ST` | `'OvoidRi 20mm, 15° (R10)...'` | Cadena descriptiva con el resumen de piezas y longitudes |
| `(300B,1012)` | `LO` | `'2015-11-18T09:07:31'` | Fecha de creación de la plantilla del aplicador |
| `(300B,1030)` | `DS` | `'51.2688512363718'` | Longitud de protrusión de la sonda IU (en mm) |
| `(300B,1031)` | `LO` | `'IUProtrusion_1st marker_1st marker'` | Marcador de referencia para la protrusión IU |
| `(300B,103B)` | `DS` | `'1'` | Indicador de estado de reconstrucción del aplicador |

#### B. Etiquetas privadas en cada ítem de `ChannelSequence`
| Tag | VR | Ejemplo | Significado en Oncentra Brachy |
| :--- | :---: | :--- | :--- |
| `(300B,0010)` | `LO` | `'NUCLETRON'` | Private Creator ID |
| `(300B,1000)` | `IS` | `'1'`, `'2'`, ... | Índice interno del canal |
| `(300B,100E)` | `DS` | `'2'` | Tipo de reconstrucción del canal (`2` = desde librería) |
| `(300B,1013)` | `LO` | `'@.O1'`, `'@.O2'`, `'@.IUSuspension.IU'`, `'@.O1.N1R'` | Dirección jerárquica (`jointAddress`) en el árbol XML `(300B,100D)` |
| `(300B,1027)` | `DS` | `'6.0'` (ovoides/agujas), `'11.974'` (IU) | *Tip length* / offset distal desde el extremo del canal hasta la 1.ª parada (mm) |
| `(300B,1032)` | `DS` | `'0.0'` | Offset adicional de calibración del canal (mm) |

#### Estructura interna del XML en `(300B,100D)`
El documento XML `<dataset>` consta de dos bloques principales:
1. **`<build>`**:
   * `<assembly>`: Define en un bloque `CDATA` el árbol de ensamblaje `<configuration partset="110270-20">` con las piezas seleccionadas (`189722-04A`, `189735-06`, `110241-03R`, `110231-35`, etc.) y las rotaciones escalares internas de sus articulaciones (`<pose rotation="..." translation="0" />`).
   * `<rules id="110270-20">`: Reglas de validación y compatibilidad del aplicador Utrecht.
   * `<part id="...">`: Definición geométrica completa de cada pieza en formato XML de la librería de aplicadores de Elekta (`<information>`, `<centerCurve tipLength="6">`, `<lumen>`, `<anchorPoints>`, `<connectors>`, `<skin>`). De este mismo formato XML se extrajo originalmente el archivo `UtrechtConfiguration.json` del módulo.
2. **`<transforms>`**:
   * Contiene las matrices homogéneas $4 \times 4$ (serializadas por filas de 16 números en el atributo `matrix`) para cada nodo del árbol cinemático (`jointAddress="@"`, `"@.O1"`, `"@.O1.OvoidRi"`, `"@.O1.N1R"`, `"@.O2"`, `"@.IUSuspension"`, `"@.IUSuspension.IU"`).

#### Relación Matemática Exacta entre `<transforms>` y Coordenadas DICOM LPS
Las matrices $T_{\text{addr}} \in \text{SE}(3)$ almacenadas en `<transforms>` son **transformaciones relativas respecto al nodo padre** en el árbol de ensamblaje:
* La pose del soporte principal (`189722-04A`) viene dada por $T_{@}$.
* La pose global de un componente hijo (por ejemplo `@.O1` o `@.IUSuspension.IU`) en el sistema de referencia interno de Oncentra se obtiene componiendo la cadena cinemática desde la raíz `@`:
  $$T_{\text{xml}}(\text{@.O1}) = T_{@} \, T_{\text{@.O1}}, \qquad T_{\text{xml}}(\text{@.IUSuspension.IU}) = T_{@} \, T_{\text{@.IUSuspension}} \, T_{\text{@.IUSuspension.IU}}$$
* El sistema de coordenadas del visor 3D interno de Oncentra (donde está expresado $T_{@}$) está rotado $+90^\circ$ alrededor del eje $X$ respecto al sistema **DICOM Paciente (LPS)**. La matriz de cambio de base exacta entre el espacio XML de `<transforms>` y DICOM LPS es:
  $$R_{\text{xml}\to\text{LPS}} = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 0 & -1 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}$$
  Es decir, para cualquier punto $(x_{\text{xml}}, y_{\text{xml}}, z_{\text{xml}})$ obtenido al aplicar $T_{\text{xml}}$ a la curva local `<centerCurve>` de la pieza:
  $$\begin{pmatrix} x_{\text{LPS}} \\ y_{\text{LPS}} \\ z_{\text{LPS}} \end{pmatrix} = \begin{pmatrix} x_{\text{xml}} \\ -z_{\text{xml}} \\ y_{\text{xml}} \end{pmatrix}$$
  Y respecto al sistema **RAS de 3D Slicer**:
  $$R_{\text{xml}\to\text{RAS}} = \begin{pmatrix} -1 & 0 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}, \qquad T_{\text{RAS}} = R_{\text{xml}\to\text{RAS}} \, T_{\text{xml}}$$
  Al verificar numéricamente esta relación sobre `temp/plan.dcm`, la diferencia entre los puntos de `<centerCurve>` transformados mediante $R_{\text{xml}\to\text{LPS}} \, T_{@} \, T_{\text{@.O1}}$ y las coordenadas `ControlPoint3DPosition` en `ChannelSequence` es de $4.1 \times 10^{-7}\text{ mm}$ (precisión de punto flotante).

---

## 6. Inteligencia Artificial (MONAI + Geomstats) y Anotación en Variedades de Lie

UtrechtTool incorpora un módulo de anotación y exportación de datos diseñado específicamente para el entrenamiento de redes neuronales convolucionales 3D con **MONAI** combinadas con cabezas de regresión geométrica sobre **variedades Riemannianas** con **Geomstats** (`dataset_exporter.py`).

El objetivo final es predecir de forma automática la posición y orientación 6D del aplicador respecto al sistema de coordenadas de la resonancia magnética pélvica, así como la trayectoria curva de las agujas intersticiales.

### 6.1 Fase 1: Posicionamiento 6D del Aplicador sobre Variedades de Lie $\text{SE}(3) / \text{SO}(3)$

Una transformación rígida en 3D pertenece al grupo euclídeo especial:
$$\text{SE}(3) \cong \text{SO}(3) \ltimes \mathbb{R}^3$$
Dado que el aplicador Utrecht es un mecanismo multi-cuerpo articulado (soporte central + 2 tubos de ovoide que rotan en bisagra + sonda intrauterina con traslación y ángulo fijos), su espacio de estados geométrico reside en una **variedad producto Riemaniana**:
$$\mathcal{M}_{\text{Utrecht}} = \underbrace{\text{SE}(3)}_{\text{Soporte}} \times \underbrace{\text{SO}(2)}_{\theta_1} \times \underbrace{\text{SO}(2)}_{\theta_2} \times \underbrace{\text{SE}(3)}_{\text{Ajuste IU}}$$

#### Desacoplamiento de Rotación y Traslación: Pivote Anatómico ($\vec{p}_{\text{pivot}}$)
En la librería de Oncentra (`UtrechtConfiguration.json`), el origen del soporte (`189722-04A`) está situado en el extremo del mango (fuera de la pelvis del paciente, a más de $200\text{ mm}$ de los ovoides).
* Si una red predijera la traslación de dicho origen lejano, un error angular de solo $1^\circ$ en $\text{SO}(3)$ induciría un error parásito de más de $3.5\text{ mm}$ en la traslación, acoplando artificialmente ambas variables.
* **Solución**: El exportador traslada el marco de referencia canónico del soporte al **punto pivote medio de las bisagras** $\vec{p}_{\text{pivot}} = \frac{1}{2}(\vec{c}_{\text{OVOID1FIX}} + \vec{c}_{\text{OVOID2FIX}})$, situado en $(0, 14.0, 0)\text{ mm}$ en el centro geométrico del aplicador dentro de la pelvis.

#### Sistema Centrado en el Volumen de Imagen (`ImgCenter`)
Para desacoplar el aprendizaje de la posición de la camilla del escáner, las transformaciones objetivo se expresan en un marco local ortonormal centrado en el campo de visión (FOV) de la resonancia:
$$T_{\text{pivot}\to\text{ImgCenter}} = T_{\text{ImgCenter}\to\text{RAS}}^{-1} \cdot T_{\text{pivot}\to\text{RAS}}$$
* La rotación relativa $R \in \text{SO}(3)$ representa la orientación del aplicador respecto a los ejes principales de adquisición de la RM.
* La traslación $\vec{t}$ se exporta tanto en milímetros como normalizada en $[-1, 1]^3$ respecto a las dimensiones de la caja envolvente del volumen.

#### Álgebra de Lie y Métrica Geodésica Riemaniana
En Geomstats (`GEOMSTATS_BACKEND = "pytorch"`), las capas densas de la red predicen vectores en el álgebra de Lie (espacio tangente en la identidad) $\mathfrak{se}(3) \cong \mathbb{R}^6$ o $\mathfrak{so}(3) \cong \mathbb{R}^3$, proyectándose de forma exacta a la variedad mediante la aplicación exponencial:
$$R_{\text{pred}} = \exp_{\text{SO}(3)}(\lfloor \vec{\omega} \rfloor_\times) \in \text{SO}(3)$$
La función de pérdida no emplea MSE matricial, sino la **distancia geodésica canónica bi-invariante**:
$$\mathcal{L}_{\text{SO}(3)}(R_{\text{pred}}, R_{\text{gt}}) = d_{\text{SO}(3)}^2(R_{\text{pred}}, R_{\text{gt}}) = \left\| \log_{\text{SO}(3)}\!\left( R_{\text{gt}}^\top R_{\text{pred}} \right) \right\|_{\mathfrak{so}(3)}^2 = \left\| \operatorname{logm}\!\left( R_{\text{gt}}^\top R_{\text{pred}} \right) \right\|_F^2$$

---

### 6.2 Fase 2: Reconstrucción Intersticial de Agujas (Modelo Planar de Grado 2)

Una vez posicionado el aplicador y conociendo la pose $N_{1T} \in \text{SE}(3)$ del conector de cada aguja en el ovoide y la longitud física insertada $L$ (dato clínico de quirófano):

1. **Recorte Tubular 3D Local (*Connector-Aligned Cylindrical Crop*)**:
   Mediante `torch.nn.functional.grid_sample`, se recorta un prisma local de $24 \times 24 \times (L + 10)\text{ mm}$ orientado con el eje de salida $+Z$ del conector. En este volumen rectificado, todas las agujas de cualquier paciente nacen siempre del mismo vóxel en la base y ascienden a lo largo de $+Z$.
2. **Modelo Planar Cuadrático**:
   En el marco local del conector $N_{1T}$, la aguja flecta en un plano vertical rotado un ángulo acimutal $\phi \in \text{SO}(2)$ con ecuación $x'(z') = a_2 (z')^2 + a_1 z'$ ($a_0 = 0$ por anclaje rígido al orificio).
3. **Inversión Analítica de Longitud de Arco**:
   La relación entre la longitud física $L$ y la profundidad axial $z_{\text{end}}$ se resuelve en microsegundos y de forma diferenciable mediante la primitiva analítica $F(u)$ y Newton-Raphson:
   $$L(z_{\text{end}}) = \frac{F(2 a_2 z_{\text{end}} + a_1) - F(a_1)}{4 a_2}, \qquad \frac{dL}{dz} = \sqrt{1 + (2 a_2 z + a_1)^2}$$
4. **Pérdida de Trayectoria 3D**:
   La red predice $(\phi \in \text{SO}(2), a_1, a_2)$ o el vector de deflexión transversal en la punta $\vec{d}_{\text{tip}} \in \mathbb{R}^2$, y se evalúa la pérdida cuadrática media sobre $K=20$ posiciones de parada a lo largo de la longitud de arco $s \in [0, L]$.

> [!TIP]
> Para una descripción actualizada de la arquitectura real de agujas (`NeedleTrajectoryNet` V4: recortes cilíndricos rectificados, `SpatialSoftArgmax2D`, ajuste parabólico en voladizo equivariante, cabeza 1D de punta `feat_c + 4` y fusión Bayesiana MAP), métricas en 5-fold CV y hoja de ruta clínica, consulte: **[Modelos de IA y Hoja de Ruta Clínica](MODELOS_IA_Y_HOJA_RUTA_CLINICA.md)**.

---

### 6.3 Estructura del Dataset Exportado para MONAI

El exportador de UtrechtTool genera una estructura completamente estandarizada:

```text
UtrechtDataset/
├── dataset.json                      # Manifiesto compatible con MONAI
└── cases/
    └── case_PATIENT_20261027_174500/
        ├── mri.nii.gz                # Volumen de resonancia magnética original
        ├── annotation_se3.json       # Metadatos completos, matrices SE(3) y cinemática
        └── targets_geomstats.npz     # Tensores NumPy float32 listos para PyTorch
```

#### Tensores incluidos en `targets_geomstats.npz`:
* `support_pivot_SE3`: Matriz $4 \times 4$ en $\text{SE}(3)$ de la pose canónica en `ImgCenter`.
* `support_R_SO3`: Matriz $3 \times 3$ en $\text{SO}(3)$ ($\det(R) = +1.0$).
* `support_rotvec_so3`: Vector de 3 dimensiones en el álgebra de Lie $\mathfrak{so}(3)$.
* `support_trans_mm` / `support_trans_norm`: Vector de traslación en mm y en $[-1, 1]^3$.
* `support_twist_se3`: Vector twist de 6 dimensiones en el álgebra de Lie $\mathfrak{se}(3)$.
* `kinematics`: Vector $[\theta_1, \theta_2, \text{TipO1}, \text{TipO2}, \text{TipIU}]$ en $\text{SO}(2)^2 \times \mathbb{R}^3$.
* `needles_poly2`: Matriz $10 \times 4$ con $[a_2, a_1, \phi, z_{\text{end}}]$ para los 10 canales estándar.
* `needles_active_mask`: Máscara binaria de 10 dimensiones indicando presencia de cada aguja.
* `needles_connectors_SE3`: Tensor $10 \times 4 \times 4$ con la pose de salida de cada canal.
* `needles_sampled_arc_pts`: Tensor $10 \times 20 \times 3$ con 20 puntos de control equiespaciados en longitud de arco por aguja.

---

### 6.4 Fase 3: Preprocesamiento y Data Augmentation Equivariante en SE(3) (MONAI)

El módulo [`training/transforms.py`](../training/transforms.py) establece el pipeline de preparación de datos y aumento sintético de muestras garantizando consistencia geométrica:

1. **Carga y Estandarización Espacial**:
   * Carga de volúmenes DICOM / NIfTI y orientación canónica en coordenadas anatómicas **RAS** (`Orientationd`).
   * Remuestreo bilineal a espaciado isotrópico de $1.0 \times 1.0 \times 1.0\text{ mm}^3$ (`Spacingd`).
   * Recorte/relleno a caja espacial estándar de $160 \times 160 \times 64$ vóxeles (`ResizeWithPadOrCropd`).
   * Normalización robusta de intensidades en percentiles $[1, 99]$ escalada a $[0, 1]$ (`ScaleIntensityRangePercentilesd`).

2. **Canales de Coordenadas 3D (CoordConv3D)**:
   * [`AddCoordChannelsd`](../training/transforms.py): Concatena 3 canales adicionales con las coordenadas espaciales continuas normalizadas $[-1, 1]^3$ a lo largo de los ejes $(X, Y, Z)$, convirtiendo el tensor de entrada de $(1, H, W, D)$ a $(4, H, W, D)$. Proporciona a los filtros convolucionales referencia explícita del posicionamiento absoluto en el volumen.

3. **Data Augmentation Equivariante en $\text{SE}(3)$**:
   * [`UpdateSE3PoseWithSpatialAugmentationd`](../training/transforms.py): Aplica una rotación afín aleatoria $(\pm 10^\circ)$ y traslación $(\pm 10\text{ mm})$ a la imagen tridimensional mediante `grid_sample`.
   * **Equivariancia en el Grupo de Lie**: La pose canónica del soporte se transforma de forma matemáticamente exacta:
     $$T_{\text{new}} = M_{\text{aug}} \cdot T_{\text{orig}} \in \text{SE}(3)$$
   * La matriz de rotación resultante se proyecta a $\text{SO}(3)$ mediante descomposición polar SVD asegurando $\det(R_{\text{new}}) = +1.0$ y ortogonalidad estricta. Los vectores en el álgebra de Lie $\mathfrak{so}(3)$ y $\mathfrak{se}(3)$ y los puntos diana de las agujas se recalculan instantáneamente.

---

### 6.5 Fase 4: Arquitectura Neuronal Híbrida 3D + Cabezas Riemanianas

El módulo [`training/models.py`](../training/models.py) implementa la red neuronal [`ApplicatorPoseRiemannianNet`](../training/models.py):

```
                   Volumen MRI (4, H, W, D) [1 MRI + 3 CoordConv]
                                       |
                                       v
               +-----------------------------------------------+
               |     Backbone Convolucional 3D (MONAI / ResNet)|
               +-----------------------+-----------------------+
                                       |
                     +-----------------+-----------------+
                     |                                   |
                     v                                   v
             [Feature Maps 3D]               [Atención Espacial 3D]
                     |                                   |
                     +-----------------+-----------------+
                                       | (Contexto + Centroide)
                                       v
     +-------------------+-------------------+-------------------+-------------------+
     |                   |                   |                   |                   |
     v                   v                   v                   v                   v
[Cabeza Rotación]   [Cabeza Traslación] [Cabeza Bisagras]   [Cabeza Puntas]     [Decodificador]
 Gram-Schmidt 6D      Pivote Anatómico    Ovoides theta_1,    Avances TipO1,      Cinemático
  R in SO(3)          t in [-1, 1]^3      theta_2 in SO(2)^2  TipO2, TipIU (mm)   Diferenciable
```

1. **Backbone Convolucional 3D**:
   * Arquitectura ResNet-18 3D de MONAI compactada (`block_inplanes=[8, 16, 32, 64]`) para garantizar alta velocidad de inferencia y bajo consumo de VRAM en estaciones clínicas sin pérdida de capacidad representacional.
2. **Atención Espacial 3D y Evolución a `heatmap_kabsch` (Actualización 2026-12-26)**:
   * *(Histórico legado `monai_resnet18`)*: Descriptor intracavitario en `_extract_intracavitary_desc` (`mri.clamp(min=0.15)` + erosión `(5,5,3)`) con `proto_bank`. **Incompatible con `e766efc+`.**
   * *(Arquitectura activa `heatmap_kabsch`, `2.875.529` parámetros)*: `KeypointHeatmapUNet3D` opera sobre 4 canales físicos locales equivariantes (`[mri, dark, bright, grad]`, **sin CoordConv absoluto**) y predice 6 puntos clave intracavitarios (`KP0–KP5`) vía DSNT. Desde `e08cb2d`, la rotación $R \in \text{SO}(3)$ se obtiene directamente por **Kabsch SVD uniforme analítico** en `float32` con guardia de reflexión ($\det R = +1$), eliminando el sesgo hacia `R_fallback` de `head_rot6d_delta`.
3. **Representación de Rotación Continua 6D (Gram-Schmidt)**:
   * La cabeza de rotación predice un tensor continuo en $\mathbb{R}^6$. Mediante la parametrización de Zhou et al. (CVPR 2019), se proyecta a $\text{SO}(3)$ mediante normalización y productos vectoriales ortogonales:
     $$\vec{x} = \frac{\vec{a}_1}{\|\vec{a}_1\|}, \qquad \vec{z} = \frac{\vec{x} \times \vec{a}_2}{\|\vec{x} \times \vec{a}_2\|}, \qquad \vec{y} = \vec{z} \times \vec{x}$$
   * Garantiza continuidad topológica en todo $\mathbb{R}^6$ sin discontinuidades de signo como ocurre en los cuaterniones ($\pm q$) ni singularidades tipo *gimbal lock* de los ángulos de Euler.
4. **Cabeza de Traslación Desacoplada y Warm-Start**:
   * Proyección lineal no restringida (sin funciones `tanh` acotadas que provocaban saturación artificial de gradientes), con inicialización en el centroide anatómico del volumen para convergencia global robusta en milímetros físicos.
5. **Decodificador Cinemático Diferenciable**:
   * El método `decode_forward_kinematics(R_SO3, trans_mm, hinge_angles_rad)` aplica las transformaciones cinemáticas directas en GPU para calcular las coordenadas tridimensionales en milímetros de:
     * El pivote anatómico central $\vec{p}_{\text{pivot}}$.
     * La punta del ovoide derecho $\vec{p}_{\text{ov1}}$.
     * La punta del ovoide izquierdo $\vec{p}_{\text{ov2}}$.
     * La punta de la sonda intrauterina $\vec{p}_{\text{iu}}$.

---

### 6.6 Etapa 2: Red de Trayectoria de Agujas Intersticiales (`NeedleTrajectoryNet`)

El módulo [`training/needle_models.py`](../training/needle_models.py) implementa la red especializada en la reconstrucción submétrica de cada aguja activa:

```
           Volumen RM (4D) + Poses Conectores SE(3) [O1 y O2]
                                  |
                                  v
     +----------------------------------------------------------+
     | Muestreo Cilíndrico Canónico (extract_needle_crops)      |
     | [Cilindros locales 32x32x32 orientados con eje Z' canal] |
     +----------------------------+-----------------------------+
                                  |
                                  v
     +----------------------------------------------------------+
     | Backbone 3D CNN con GroupNorm(8) [Inmune a batch_size]   |
     +----------------------------+-----------------------------+
                                  |
             +--------------------+--------------------+
             |                                         |
             v                                         v
   [Integrador Rayos Curvos]                 [Banco Prototipos RBF]
   Vacío de señal en cuadrante físico       Residual gaussiano indexado
   O1 (X' > 0) y O2 (X' < 0)                 por pose SE(3) del conector
             |                                         |
             +--------------------+--------------------+
                                  |
                                  v
         [Fusión Analítica Bayesiana MAP con Espesor de Corte]
           Prior Regla Quirófano (sigma=0.5) + Red RM + PVE
                                  |
                                  v
             Salidas: delta_L (mm), phi (rad), a1, Tip (mm)
```

1. **Muestreo Cilíndrico Canónico ([`extract_needle_cylindrical_crops`](../training/needle_models.py))**:
   - Para cada uno de los hasta 10 canales activos, utiliza las matrices de conector $T_{\text{conn}} \in \text{SE}(3)$ para generar una malla de muestreo 3D cilíndrica alineada con la dirección de salida del ovoide.
   - Corrige la convención de ejes en `F.grid_sample` (`grid = torch.stack([norm_z, norm_y, norm_x], dim=-1)`), asegurando que el eje $Z'$ coincida exactamente con la trayectoria longitudinal del catéter.
2. **Backbone Convolucional con Group Normalization**:
   - Sustitución de `BatchNorm3d` por `nn.GroupNorm(num_groups=8, ...)`, garantizando invariancia al tamaño del lote (`batch_size=2`) y al número variable de agujas activas por paciente.
3. **Ajuste Parabólico en Voladizo Equivariante (`_fit_cantilever_deflection`) y Cabeza 1D de Punta V4 (Actualización 2026-12-26, commits `bc79bd8` + `844b80e`)**:
   * *(Los antiguos módulos `proto_bank`, `rbf_dtip`, `rbf_len`, `_curved_ray_dark_void_dtip` y `nearest_5` fueron eliminados porque impedían entrenar la CNN 3D de forma efectiva.)*
   * `NeedleTrajectoryNet` V4 (`202.214` parámetros) procesa únicamente el canal RM en la CNN 3D anisotrópica (`GroupNorm`, `GELU`), predice la línea central sub-píxel con `SpatialSoftArgmax2D` (`16×16`), ajusta analíticamente $x'(z) = c_x z^2, \; y'(z) = c_y z^2$ (equivariante en $\phi$, con tangencia $a_1 = 0$) y concatena `[feat_prof (64), i_ctr@32×32, i_contrast, di_dz, prior_prof]` (`feat_c + 4 = 68` canales) en `tip_head_1d`.
   * Incluye aumentación exacta de *roll* axial de 360° (`apply_random_axial_roll_torch`) y supervisión en el marco local del conector muestreado.
4. **Fusión Bayesiana MAP con Espesor de Corte y Cota PVE**:
   * Combina la lectura de regla (`L_tool`, `sigma_tool_default = 2.5 mm` en V4, cableado desde la GUI de Slicer), la media/varianza de la distribución 1D visual y la cota inferior física de volumen parcial $\sigma_{\text{PVE}}^2 = (s_z / \sqrt{12})^2$.

---

### 6.7 Optimización, Funciones de Pérdida y Métricas Clínicas

Los módulos [`training/losses.py`](../training/losses.py), [`training/needle_losses.py`](../training/needle_losses.py), [`training/metrics.py`](../training/metrics.py) y [`training/needle_metrics.py`](../training/needle_metrics.py) completan el pipeline de entrenamiento:

#### A. Pérdidas Geodésicas Riemanianas y de Agujas
* **Geodésica en $\text{SO}(3)$ ([`RiemannianGeodesicLossSO3`](../training/losses.py))**:
  Formulación basada en la norma de Frobenius de la componente antisimétrica:
  $$\sin \theta = \frac{\|R_{\text{rel}} - R_{\text{rel}}^\top\|_F}{2\sqrt{2}}, \qquad \cos \theta = \frac{\operatorname{Tr}(R_{\text{rel}}) - 1}{2}, \qquad \theta = \operatorname{atan2}(\sin \theta, \cos \theta)$$
  Elimina el truncamiento de $\arccos(1-\epsilon)$ en $\theta = 0$ y asegura gradientes estables sin divisiones por cero.
* **Geodésica en $\text{SO}(2)$ ([`RiemannianGeodesicLossSO2`](../training/losses.py))**: Distancia circular para los ángulos de apertura de bisagras de ovoides.
* **Pérdida Multitarea de Agujas ([`NeedleMultiTaskLoss`](../training/needle_losses.py))**:
  Combina la pérdida heterocedástica de discrepancia de longitud $\mathcal{L}_{\Delta L}$, pérdida circular de Von Mises para el ángulo acimutal $\mathcal{L}_{\phi}$, pérdida elástica de curvatura $\mathcal{L}_{a_1}$ y pérdida de distancia euclídea de punta y trayectoria $\mathcal{L}_{\text{tip}} + \mathcal{L}_{\text{mtre}}$.

#### B. Resultados Clínicos Verificados — Auditoría Sin Fuga (2026-12-26)

> [!WARNING]
> Los resultados históricos de noviembre (`MTRE = 1.13 mm` / `100%` en Etapa 1; `Tip = 1.04 mm` / `94.44%` en Etapa 2) estaban inflados por fuga de datos (1 RM duplicada) y memorización vía `proto_bank`. Se muestran aquí las métricas reales verificadas sin fuga sobre **14 RM únicas (84 agujas activas)**. Detalle completo en [`MODELOS_IA_Y_HOJA_RUTA_CLINICA.md`](MODELOS_IA_Y_HOJA_RUTA_CLINICA.md).

| Etapa / Protocolo | Métrica | Media | Mediana | Máx / Nota |
| :--- | :--- | :---: | :---: | :--- |
| **Etapa 1 (`heatmap_kabsch` `ep80`, 14 casos: 12 train + 2 val)** | Rotación (`kabsch_svd`, `e08cb2d`) | **`2.58°`** | **`1.73°`** | `6.69°` *(antes `6.60° / 6.13°`)* |
| **Etapa 1 (`heatmap_kabsch` `ep80`, 14 casos: 12 train + 2 val)** | Pivote (~172 mm palanca) | **`4.85 mm`** | **`3.14 mm`** | `17.19 mm` *(antes `17.09 / 17.15 mm`)* |
| **Etapa 1 (Slicer CPU, val no visto `145602`, `1.40 s`)** | O1 / O2 / Rot / Pivote | — | — | `1.70 mm` / `1.57 mm` / `5.95°` / `17.01 mm` |
| **Etapa 2 (`NeedleTrajectoryNet` V4, 5-fold CV estricto, 84 agujas)** | Error Punta (`tip`) | **`3.32 mm`** | **`2.48 mm`** | F1–F2, F4–F5: `2.25–3.17 mm`; F3 (retracciones): `6.19 mm` |
| **Etapa 2 (`NeedleTrajectoryNet` V4, 5-fold CV estricto, 84 agujas)** | MTRE Trayectoria | **`1.39 mm`** | **`1.05 mm`** | Baseline recta `L_nom`: `1.51 / 1.16 mm` |
| **Etapa 2 (`NeedleTrajectoryNet` V4, 5-fold CV estricto, 84 agujas)** | Error `\|L_map\|` / `\|L_vis\|` | **`1.90 / 2.35 mm`** | — | Baseline recta `\|L_nom\|`: `1.87 mm` |
| **Etapa 2 (`NeedleTrajectoryNet` V4, 5-fold CV estricto, 84 agujas)** | **Éxito clínico (`tip<2 mm`, `mtre<1.5 mm`)** | **`34.5%`** | — | Baseline recta `L_nom`: `20.2%` (+14.3 pp) |

#### C. Checkpoints Activos (2026-12-26)
- `models/latest_applicator_model_heatmap_kabsch_ep80.pth` (`36,880,097 B`, SHA-256 `1d018955…cb337`, requiere `e08cb2d+`).
- `models/needle_model_v4_cnn.pth` (`820,016 B`, SHA-256 `89219221…a99`, requiere `844b80e+`).
- *(Los antiguos `models/applicator_model*.pth` y `models/needle_model*.pth` de noviembre son obsoletos/incompatibles.)*

Para el desglose histórico paso a paso de cada alternativa explorada y descartada durante el desarrollo, consulte:
- 📜 **[Evolución Cronológica del Modelo y los Datos](EVOLUCION_CRONOLOGICA_MODELO_Y_DATOS.md)**
- 🏥 **[Modelos de IA y Hoja de Ruta Clínica](MODELOS_IA_Y_HOJA_RUTA_CLINICA.md)**.



