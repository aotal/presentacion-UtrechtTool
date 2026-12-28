# UtrechtTool — ICM Knowledge Bundle (presentación 15 min)

Paquete lateral **no invasivo** que audita las fuentes de `/home/agente/UtrechtTool` (commit `d1f7d71`) y destila ideas, citas literales verificadas y afirmaciones numéricas para alimentar `manim-composer`, `manim` y `slide-architect`. No modifica ni mueve ningún archivo del repositorio original.

## Dónde vive cada cosa

| Carpeta | Contenido |
| :--- | :--- |
| `sources/` | Fuentes copiadas en `sources/raw/` (inmutables) y fichas `live`/`leftover`/`ghost` |
| `concepts/` | Una idea verificada por ficha, con citas literales comprobadas por `_tools/quotes.py` |
| `claims/` | Afirmaciones numéricas y discrepancias código-vs-doc verificadas |
| `plans/` | Ruta de la charla de 15 min para físicos médicos (sin guion literal) |
| `_meta/` | Esquema, alias de fuentes (`sources.txt`) y lista de exclusión PHI (`keep-out.txt`) |
| `_tools/` | `quotes.py`, `links.py`, `index.py` (librería estándar Python) |

## Enrutado rápido

| Si necesitas… | Abre |
| :--- | :--- |
| Construir o actualizar diapositivas / `scenes.md` | [plans/presentacion-15min.md](plans/presentacion-15min.md) |
| Citar una idea exacta | [concepts/_index.md](concepts/_index.md) y solo las fichas enlazadas por el plan |
| Comprobar una cifra o discrepancia de fórmula | [claims/metricas-y-formulas.md](claims/metricas-y-formulas.md) |
| Ver qué partes del repo son `live` vs `leftover`/`ghost` | [sources/_index.md](sources/_index.md) |

## Comprobaciones

```bash
python3 -I _tools/quotes.py --show-cuts
python3 -I _tools/links.py
python3 -I _tools/index.py sources concepts claims plans
```
