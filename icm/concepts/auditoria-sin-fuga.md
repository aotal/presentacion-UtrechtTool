---
type: concept
description: Invalidación de métricas previas por fuga de 1 RM duplicada y memorización vía proto_bank, reemplazo por 5-fold CV real y análisis del Fold 3.
tags: [auditoria, validacion, fold3]
status: said by the speaker (modelos §4)
---

# Auditoría sin fuga y concentración del error en el Fold 3

Las métricas de noviembre de 2026 se invalidaron tras detectar una RM duplicada y memorización de plantillas; al evaluar sin fuga en 5-fold CV estricto por paciente, `V4` supera a la *baseline* recta y a `V3`, y el error residual se concentra en los casos de retracción severa del Fold 3.

## In their words

- "de 15 carpetas, solo hay 14 RM únicas" (modelos §4.1)
- "la auditoría de pesos demostró que la CNN 3D nunca recibió aprendizaje efectivo" (modelos §4.1)
- "El principal cuello de botella actual es el tamaño y la diversidad de la cohorte, no la arquitectura." (modelos §4.3)
- "Priorizar la incorporación de casos con retracción tisular ... para cerrar la brecha del Fold 3" (modelos §7.1)

## Where it stops

- Con solo 14 RM únicas (11 de entrenamiento por pliegue), la ablación visual pura sin *prior* (`V3`) muestra alta varianza y debe reevaluarse cuando haya más casos únicos.

## Related

- [fusion-bayesiana-pve](fusion-bayesiana-pve.md), [presentacion-15min](../plans/presentacion-15min.md)
