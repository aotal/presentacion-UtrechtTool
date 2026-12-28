---
type: source
description: Desglose de parámetros entrenables medidos en PyTorch frente a operadores analíticos libres de pesos.
tags: [live, leftover, parametros]
status: verified (commit d1f7d71)
---

# Fuente: CAPAS_ENTRENABLES_Y_COMPONENTES_ANALITICOS.md

- **Archivo raw:** `sources/raw/CAPAS_ENTRENABLES_Y_COMPONENTES_ANALITICOS.md` (alias `capas`).
- **Universo:** `live` para `heatmap_kabsch` (`2.875.529`) y `NeedleTrajectoryNet` V4 (`202.214`); **`leftover`** para `monai_resnet18` y `mednext`; **`ghost`** para `proto_bank`, `rbf_dtip`, `rbf_len` y `nearest_5` (eliminados).

## Gaps
- `head_rot6d_delta` (`36.230` params) sigue instanciada en `models.py` solo por compatibilidad de `state_dict`, aunque el `forward` usa Kabsch SVD analítico.
