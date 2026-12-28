# concepts - Una idea atómica verificada por archivo

One job: condensar una única idea matemática o clínica usando únicamente citas literales de `sources/raw/` bajo `## In their words`.

## Check
- `python3 -I _tools/quotes.py --show-cuts` pasa sin errores.
- `python3 -I _tools/links.py` pasa sin enlaces rotos.
- Todo dato que supere lo citado va en `## Note` como propuesta.
