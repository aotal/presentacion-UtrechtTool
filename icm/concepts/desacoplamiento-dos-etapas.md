---
type: concept
description: Separar el problema en pose intracavitaria y agujas intersticiales con puerta humana obligatoria e inferencia local en CPU.
tags: [arquitectura, seguridad, cpu]
status: said by the speaker (modelos §1)
---

# Desacoplamiento en dos etapas y soberanía local

El problema geométrico de braquiterapia IC/IS en RM T2 se divide en dos redes compactas e independientes acopladas a operadores analíticos exactos, con revisión humana obligatoria entre etapas y ejecución íntegra en CPU local.

## In their words

- "El soporte rígido, los ovoides y el tándem ocupan decenas de centímetros; las agujas ProGuide tienen" (modelos §1)
- "Separar ambas etapas evita que el gradiente intracavitario ahogue a las agujas." (modelos §1)
- "El 100% de la inferencia ocurre localmente en CPU" (modelos §1)
- "no genera automáticamente el plan final ni las agujas; exige que el especialista valide o refine la pose intracavitaria antes de lanzar la Etapa 2 sobre los conectores verificados." (modelos §1)

## Where it stops

- El modo actual es asistido (*human-in-the-loop*), nunca autónomo ni sustituto de la firma del radiofísico.

## Related

- [palanca-y-cuasi-planaridad](palanca-y-cuasi-planaridad.md), [presentacion-15min](../plans/presentacion-15min.md)
