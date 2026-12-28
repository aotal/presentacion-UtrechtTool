---
type: concept
description: Los 6 puntos clave dentro del FOV de RM son casi coplanares y un error angular se amplifica por un brazo de palanca de ~176 mm hasta el pivote.
tags: [etapa1, svd, palanca]
status: said by the speaker (modelos §2.1)
---

# Cuasi-planaridad de keypoints y efecto palanca en SO(3)

Los seis puntos clave anatómicos visibles en RM forman una lámina casi plana, de modo que pequeñas imprecisiones fuera del plano inducen rotación residual que el brazo de palanca hasta el pivote externo amplifica en milímetros.

## In their words

- "los 6 puntos clave abarcan" (modelos §2.1)
- "Al ser casi planares (3.er valor singular muy débil), pequeñas imprecisiones fuera del plano en los keypoints se amplifican en rotación alrededor del eje longitudinal y en el pivote externo." (modelos §2.1)
- "El ponderado aprendido kabsch_weights fue descartado porque el Kabsch uniforme lo superó" (modelos §2.1)

## Where it stops

- Añadir 4 puntos clave en caras AP sin contraste (`kps10_3d`) empeoró la validación cruzada 5-fold frente a `kps6_kabsch` (8.95° vs 8.22°).

## Related

- [refinador-local-lumenes](refinador-local-lumenes.md), [presentacion-15min](../plans/presentacion-15min.md)
