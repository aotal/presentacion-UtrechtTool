---
type: concept
description: Combinación bayesiana gaussiana entre la regla de quirófano y la cabeza 1D visual con suelo irreducible de varianza por espesor de corte (s_z² / 12).
tags: [etapa2, bayes, pve]
status: said by the speaker (incertidumbre §11)
---

# Fusión Bayesiana MAP con cota física de volumen parcial (PVE)

La longitud final de la aguja combina la lectura de la regla de quirófano y la estimación visual 1D en forma cerrada gaussiana, impidiendo que la incertidumbre de la red caiga por debajo del límite físico de discretización del espesor de corte.

## In their words

- "Gracias a la conjugacidad analítica gaussiana, la distribución posterior ... tiene una solución en forma cerrada instantánea" (incertidumbre §6)
- "más del 95% de la incertidumbre longitudinal en la localización de la punta proviene directamente del espesor de corte de la RM." (incertidumbre §11.2)
- "una señal continua muestreada en celdas de tamaño ... presenta un error de discretización uniforme ... cuya varianza mínima irreducible es:" (incertidumbre §11.3)
- "Ninguna predicción visual puede tener una certidumbre artificialmente superior al límite de Shannon/Nyquist impuesto por la adquisición." (incertidumbre §11.3)

## Where it stops

- Si la punta es difusa o falta señal en RM, el sistema se repliega suavemente hacia la regla nominal (`L_tool`); sin lectura de regla (`mask_tool = 0`), devuelve solo la estimación visual.

## Related

- [voladizo-e-inversion-arco](voladizo-e-inversion-arco.md), [auditoria-sin-fuga](auditoria-sin-fuga.md)
