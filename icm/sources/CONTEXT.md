# sources - Fichas de fuentes inmutables (commit d1f7d71)

One job: catalogar qué archivo original respalda cada cita y marcar su universo (`live`, `leftover`, `ghost`).

## Check
- Ningún archivo dentro de `raw/` se edita jamás.
- `python3 -I _tools/index.py sources` regenera `_index.md`.
