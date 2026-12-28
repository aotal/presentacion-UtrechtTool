---
type: plan
description: Presentación 2D en Quarto Reveal.js de 15 minutos para físicos médicos expertos en braquiterapia (no especialistas en IA).
status: drafted
---

# Presentación 15 min: IA + Física Geométrica para UtrechtTool

**Arrives with:** *(supuesto)* ¿Cómo puede la IA acelerar la reconstrucción en RM de braquiterapia IC/IS sin convertirse en una caja negra ni comprometer la seguridad dosimétrica?
**One idea:** La precisión en cohortes pequeñas viene de acoplar redes 3D compactas y locales con geometría analítica exacta y auditoría sin fuga de datos.
**Leaves able to:** Explicar las dos etapas, el papel del refinador determinista (`pose_refiner.py`), la cota PVE en la fusión MAP y por qué el reto actual está en el Fold 3.
**Needs:** Dominio clínico de braquiterapia HDR IC/IS (tándem + ovoides, *dwell positions*, efecto de volumen parcial); sin conocimientos previos de *deep learning*.

## Orientation (draft)

Charla técnica de 15 minutos con 5 clips silenciosos de ManimCE 0.22 pensada para proyectarse en directo en formato 2D (módulos en horizontal `←`/`→`, detalle en vertical `↑`/`↓`). Requiere familiaridad con braquiterapia Utrecht en RM T2 y cierra con un protocolo asistido seguro.

## Spine

1. [desacoplamiento-dos-etapas](../concepts/desacoplamiento-dos-etapas.md): marco clínico y arquitectura en 2 etapas con CPU local (Módulos 1–2; tratamiento completo).
2. [palanca-y-cuasi-planaridad](../concepts/palanca-y-cuasi-planaridad.md): por qué `6°` en `SO(3)` se convierten en `17 mm` en el soporte (`Escena01`, Módulo 3; tratamiento completo).
3. [refinador-local-lumenes](../concepts/refinador-local-lumenes.md): cómo `0` parámetros entrenables colapsan la rotación a `0,35°` en `~0,2 s` (`Escena02`, Módulo 3; tratamiento completo).
4. [voladizo-e-inversion-arco](../concepts/voladizo-e-inversion-arco.md): *roll* 360°, tangencia `a₁ = 0` e inversión analítica por Newton-Raphson (`Escena03`, Módulo 4; tratamiento completo).
5. [fusion-bayesiana-pve](../concepts/fusion-bayesiana-pve.md): equilibrio regla vs. RM y suelo `s_z / √12` (`Escena04`, Módulo 4; tratamiento completo).
6. [auditoria-sin-fuga](../concepts/auditoria-sin-fuga.md): transparencia sin fuga, cascada real en 3D Slicer, protocolo piloto y migración a Geneva/Venezia (`Escena05`, Módulos 5–6; tratamiento completo).

## The speaker's best lines

- "Separar ambas etapas evita que el gradiente intracavitario ahogue a las agujas." (modelos §1)
- "Al ser casi planares (3.er valor singular muy débil), pequeñas imprecisiones fuera del plano en los keypoints se amplifican en rotación alrededor del eje longitudinal y en el pivote externo." (modelos §2.1)
- "Puro NumPy + SciPy ... 0 parámetros entrenables y ~0.1–0.3 s en CPU." (refiner §1)
- "El principal cuello de botella actual es el tamaño y la diversidad de la cohorte, no la arquitectura." (modelos §4.3)

## Real thing to show

- 5 clips silenciosos en `assets/anim/` (borradores `-ql` verificados con `make contact` y `make inspect`; listos para pasar a `-qh` tras validación humana).
- Tablas reales auditadas desde `mock_data/UtrechtTool/metricas_auditadas.json`.

## Claims to check before saying it

- [claims/metricas-y-formulas.md](../claims/metricas-y-formulas.md), ítems 1–4 (todos **verified**).

## Open

Para el ponente (solo puede aportarlo él):
- ¿Hay algún caso clínico anonimizado con retracción severa para sustituir el perfil ilustrativo de `Escena04`?
- ¿Desea mostrar una captura o visor interactivo `medviz-3d-studio` (NiiVue offline) en una diapositiva extra?

Para el autor (decisiones del artefacto):
- Confirmación humana para pasar las 5 animaciones de `-ql` (480p15) a `-qh` (1080p60).
- Mantener `chalkboard: true` y `embed-resources: false` (ligero para Tailscale / GitHub Pages).
