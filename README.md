# Sistemas Difusos Inteligentes — Código de las prácticas

Maestría en Inteligencia Artificial (MIA), TecNM Virtual — Posgrado
Asignatura: Sistemas Difusos Inteligentes (MPIAF0104)
Alumno: Juan Pablo Figueroa Moran — Núm. de control: M26040059
Docente: Hugo Eric Mier Lopez

## Contenido

- `tema-3/` — Actividades 7 y 8: relaciones difusas, composición máx-mín y
  máx-producto, e inferencia composicional (regla composicional de Zadeh).
  - `logica_difusa.py` — biblioteca base (conjuntos, relaciones, composición).
  - `sistema_confort.py` — sistema de confort de una habitación (granularidad 3/5/7).
  - `inferencia_composicional.py` — escenarios de la Actividad 8.
- `tema-4/` — Actividades 9, 10 y 11: modelos de Mamdani, Takagi-Sugeno y
  Tsukamoto sobre el mismo problema de climatización.
  - `climatizacion_difusa.py` — los tres modelos en un solo programa.
- `proyecto-final/` — Proyecto final (Unidad 5): sistema difuso de confort y
  eficiencia energética de una habitación (3 entradas, 2 salidas, 27 reglas).
  - `sistema_difuso_confort.py`

## Ejecución

Cada programa se ejecuta directamente con Python 3 y genera sus gráficas y
resultados en consola:

    python3 tema-4/climatizacion_difusa.py

Dependencias: `numpy` y `matplotlib`. La lógica difusa está implementada
desde cero (sin librerías de lógica difusa).
