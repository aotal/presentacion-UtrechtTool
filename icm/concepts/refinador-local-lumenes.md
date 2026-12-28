---
type: concept
description: Refinamiento determinista coarse-to-fine sobre contraste pico-menos-anillo ortogonal a O1/O2/IU con Kabsch SVD robusto y puerta de contraste.
tags: [etapa1, kabsch, determinista]
status: said by the speaker (refiner §1)
---

# Refinador geométrico local sobre lúmenes (pose_refiner.py)

Tras el *warm-start* de la Etapa 1, un algoritmo determinista de cero parámetros entrenables muestrea discos ortogonales a los canales, descarta *outliers* por IRLS y actualiza la pose rígida en `SE(3)` solo si mejora el contraste final sobre la puerta de seguridad.

## In their words

- "evalúa un disco 2D ortogonal a la tangente local" (refiner §1)
- "Filtra detecciones con contraste real y aplica Kabsch SVD recortado" (refiner §1)
- "manteniendo una puerta de seguridad ... para no aceptar nunca un ajuste peor que el warm-start inicial." (refiner §1)
- "Puro NumPy + SciPy ... 0 parámetros entrenables y ~0.1–0.3 s en CPU." (refiner §1)

## Where it stops

- Si la señal de contraste del *dummy* o del vacío hipointenso es débil (`final_contrast < 0.25`), la actualización se rechaza y conserva el *warm-start* inicial.

## Related

- [palanca-y-cuasi-planaridad](palanca-y-cuasi-planaridad.md), [presentacion-15min](../plans/presentacion-15min.md)
