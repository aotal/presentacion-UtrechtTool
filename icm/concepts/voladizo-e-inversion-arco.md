---
type: concept
description: Recorte cilíndrico local con roll axial de 360°, empotramiento parabólico a1=0 e inversión analítica exacta de longitud de arco por Newton-Raphson.
tags: [etapa2, cantilever, arco]
status: said by the speaker (needle_py §1)
---

# Viga en voladizo (a1 = 0) e inversión analítica de longitud de arco

Cada aguja intersticial se modela en el marco local de su conector con simetría acimutal de 360° y salida tangencial rígida (`a1 = 0`), resolviendo la profundidad axial `z_end` mediante inversión analítica por Newton-Raphson para respetar exactamente la longitud física `L`.

## In their words

- "Ajuste parabólico analítico ponderado en voladizo ... sobre la línea central detectada por corte. Exactamente equivariante a rotación acimutal phi." (needle_py §4)
- "Aumentación física exacta de rotación acimutal (roll) alrededor del eje Z' del conector." (needle_py §2)
- "resuelve en forma analítica cerrada la inversión de longitud de arco ... mediante Newton-Raphson" (needle_py §1)

## Where it stops

- La hipótesis `a1 = 0` asume empotramiento rígido en el canal guía del ovoide; cuando se permite holgura angular (`enforce_tangency=False`), se activa una regularización Ridge (`lambda_a1`) o la cabeza `beta_head`.

## Related

- [fusion-bayesiana-pve](fusion-bayesiana-pve.md), [presentacion-15min](../plans/presentacion-15min.md)
