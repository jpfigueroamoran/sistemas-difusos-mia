# -*- coding: utf-8 -*-
"""
sistema_confort.py
==================
Aplicación propia: SISTEMA DE CONFORT INTELIGENTE DE UNA HABITACIÓN.

Sustituye al software matemático sugerido (autorizado por el docente):
es una aplicación de consola en Python que recibe los valores de
entrada y produce la decisión del sistema difuso.

Entradas (antecedentes):
  * temperatura   — °C,  universo de discurso [0, 40]
  * humedad       — % HR, universo de discurso [0, 100]
  * luz_natural   — lux, universo de discurso [0, 1000]

Salidas (consecuentes):
  * ventilador    — potencia del ventilador / aire acondicionado,
                    % , universo de discurso [0, 100]
  * luz_artificial— intensidad de la luz artificial,
                    % , universo de discurso [0, 100]

Estructura: dos subsistemas de Mamdani que comparten la misma idea.
  * Subsistema de clima: temperatura Y humedad -> ventilador,
    con la base de reglas COMPLETA (todas las combinaciones).
  * Subsistema de iluminación: luz_natural -> luz_artificial,
    con la base de reglas completa (relación inversa).

Actividad 7:
  * Tres casos de granularidad: baja (3 valores por variable),
    media (5) y alta (7), representados con funciones de membresía.
  * Inferencia con composición máx-mín y con la composición derivada
    de la T-norma producto (máx-producto), y comparación de resultados.

Al ejecutarse imprime el reporte textual completo y genera las
gráficas en la carpeta ../resultados/.

Autor: Juan Pablo Figueroa Moran (M26040059)
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from logica_difusa import (VariableLinguistica, Regla, SistemaMamdani,
                           etiqueta_dominante)

CARPETA_RESULTADOS = Path(__file__).resolve().parent.parent / "resultados"
CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------
# Universos de discurso
# ----------------------------------------------------------------------
U_TEMPERATURA = np.arange(0.0, 40.01, 0.1)      # °C
U_HUMEDAD = np.arange(0.0, 100.01, 0.5)         # % HR
U_LUZ = np.arange(0.0, 1000.01, 5.0)            # lux
U_SALIDA = np.arange(0.0, 100.01, 0.5)          # %

# ----------------------------------------------------------------------
# Valores lingüísticos según la granularidad (número de valores)
# ----------------------------------------------------------------------
VALORES = {
    "temperatura": {
        3: ["fría", "templada", "caliente"],
        5: ["muy fría", "fría", "templada", "cálida", "caliente"],
        7: ["helada", "muy fría", "fría", "templada", "cálida",
            "caliente", "muy caliente"],
    },
    "humedad": {
        3: ["seca", "normal", "húmeda"],
        5: ["muy seca", "seca", "normal", "húmeda", "muy húmeda"],
        7: ["extremadamente seca", "muy seca", "seca", "normal",
            "húmeda", "muy húmeda", "saturada"],
    },
    "luz_natural": {
        3: ["oscura", "tenue", "brillante"],
        5: ["muy oscura", "oscura", "tenue", "clara", "brillante"],
        7: ["muy oscura", "oscura", "algo oscura", "tenue", "clara",
            "brillante", "muy brillante"],
    },
    "ventilador": {
        3: ["baja", "media", "alta"],
        5: ["muy baja", "baja", "media", "alta", "muy alta"],
        7: ["mínima", "muy baja", "baja", "media", "alta", "muy alta",
            "máxima"],
    },
    "luz_artificial": {
        3: ["baja", "media", "alta"],
        5: ["muy baja", "baja", "media", "alta", "muy alta"],
        7: ["mínima", "muy baja", "baja", "media", "alta", "muy alta",
            "máxima"],
    },
}


def construir_variables(granularidad):
    """Crea las cinco variables lingüísticas con la granularidad dada."""
    return {
        "temperatura": VariableLinguistica(
            "temperatura", "°C", U_TEMPERATURA,
            VALORES["temperatura"][granularidad]),
        "humedad": VariableLinguistica(
            "humedad", "% HR", U_HUMEDAD,
            VALORES["humedad"][granularidad]),
        "luz_natural": VariableLinguistica(
            "luz_natural", "lux", U_LUZ,
            VALORES["luz_natural"][granularidad]),
        "ventilador": VariableLinguistica(
            "ventilador", "%", U_SALIDA,
            VALORES["ventilador"][granularidad]),
        "luz_artificial": VariableLinguistica(
            "luz_artificial", "%", U_SALIDA,
            VALORES["luz_artificial"][granularidad]),
    }


def indice_salida_clima(i, j, n):
    """
    Criterio de la base de reglas del subsistema de clima.

    Se interpreta cada valor lingüístico como un nivel ordinal
    (0 = menor, ..., n-1 = mayor). La «sensación de calor» es el
    promedio normalizado de los niveles de temperatura y humedad, y
    el consecuente es el nivel de potencia más cercano a esa
    sensación: a mayor temperatura y mayor humedad, mayor potencia.
    """
    sensacion = (i + j) / (2 * (n - 1))          # entre 0 y 1
    return int(np.floor(sensacion * (n - 1) + 0.5))


def construir_sistema(granularidad):
    """
    Construye el sistema completo con la base de reglas COMPLETA:
      * clima: n x n reglas (todas las combinaciones temp x humedad);
      * iluminación: n reglas (relación inversa luz natural/artificial).
    Devuelve (sistema, matriz_clima) donde matriz_clima[i][j] es el
    índice del valor consecuente para (temperatura_i, humedad_j).
    """
    var = construir_variables(granularidad)
    n = granularidad
    reglas = []
    matriz = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            k = indice_salida_clima(i, j, n)
            matriz[i][j] = k
            reglas.append(Regla(
                {"temperatura": var["temperatura"].nombres[i],
                 "humedad": var["humedad"].nombres[j]},
                ("ventilador", var["ventilador"].nombres[k])))
    for i in range(n):
        k = n - 1 - i      # relación inversa: más luz natural, menos artificial
        reglas.append(Regla(
            {"luz_natural": var["luz_natural"].nombres[i]},
            ("luz_artificial", var["luz_artificial"].nombres[k])))
    entradas = {v: var[v] for v in ("temperatura", "humedad", "luz_natural")}
    salidas = {v: var[v] for v in ("ventilador", "luz_artificial")}
    return SistemaMamdani(entradas, salidas, reglas), matriz


# ----------------------------------------------------------------------
# Escenarios de prueba (casos demostrativos)
# ----------------------------------------------------------------------
ESCENARIOS = [
    ("A. Tarde calurosa y oscura",
     {"temperatura": 33.0, "humedad": 72.0, "luz_natural": 60.0}),
    ("B. Mañana templada y luminosa",
     {"temperatura": 23.0, "humedad": 45.0, "luz_natural": 650.0}),
    ("C. Mediodía frío y soleado",
     {"temperatura": 16.0, "humedad": 30.0, "luz_natural": 920.0}),
    ("D. Ambiente neutro",
     {"temperatura": 26.0, "humedad": 55.0, "luz_natural": 400.0}),
]

GRANULARIDADES = [(3, "baja"), (5, "media"), (7, "alta")]
COMPOSICIONES = [("min", "máx-mín"), ("producto", "máx-producto")]


def imprimir_matriz(granularidad, matriz):
    var = construir_variables(granularidad)
    temps = var["temperatura"].nombres
    hums = var["humedad"].nombres
    sal = var["ventilador"].nombres
    ancho = max(len(s) for s in sal) + 2
    print(f"  Matriz de reglas del subsistema de clima "
          f"({granularidad}x{granularidad} = {granularidad**2} reglas):")
    print("  temperatura \\ humedad | " +
          " | ".join(h.center(ancho) for h in hums))
    for i, t in enumerate(temps):
        fila = " | ".join(sal[matriz[i][j]].center(ancho)
                          for j in range(granularidad))
        print(f"  {t:<22} | {fila}")
    print("  Reglas de iluminación (relación inversa):")
    for i, nombre in enumerate(var["luz_natural"].nombres):
        k = granularidad - 1 - i
        print(f"    SI luz_natural es {nombre} ENTONCES luz_artificial "
              f"es {var['luz_artificial'].nombres[k]}")


def ejecutar_casos():
    """Corre los escenarios en las 3 granularidades x 2 composiciones."""
    resultados = {}   # resultados[(esc, gran, comp)] = dict de salidas
    for gran, nombre_g in GRANULARIDADES:
        sistema, matriz = construir_sistema(gran)
        var = construir_variables(gran)
        print("=" * 78)
        print(f"CASO DE GRANULARIDAD {nombre_g.upper()}: "
              f"{gran} valores por variable")
        print("=" * 78)
        imprimir_matriz(gran, matriz)
        print()
        for nombre_e, valores in ESCENARIOS:
            for comp, nombre_c in COMPOSICIONES:
                salidas, activ = sistema.inferir(valores, comp)
                reg = {}
                for vsal in ("ventilador", "luz_artificial"):
                    _, crisp = salidas[vsal]
                    etq, _ = etiqueta_dominante(
                        var[vsal].universo, var[vsal].conjuntos, crisp)
                    reg[vsal] = (crisp, etq)
                resultados[(nombre_e, gran, comp)] = reg
                print(f"  [{nombre_e}] comp. {nombre_c:<12} -> "
                      f"ventilador = {reg['ventilador'][0]:6.2f} % "
                      f"({reg['ventilador'][1]}), "
                      f"luz_artificial = {reg['luz_artificial'][0]:6.2f} % "
                      f"({reg['luz_artificial'][1]})")
        print()
    return resultados


def tabla_comparativa(resultados):
    """Tabla resumen: salidas por escenario, granularidad y composición."""
    print("=" * 78)
    print("TABLA COMPARATIVA DE RESULTADOS (valores defusificados, %)")
    print("=" * 78)
    print(f"{'Escenario':<34}{'Gran.':<7}{'Composición':<13}"
          f"{'Ventilador':>11}{'Luz artif.':>11}")
    for nombre_e, _ in ESCENARIOS:
        for gran, _ in GRANULARIDADES:
            for comp, nombre_c in COMPOSICIONES:
                r = resultados[(nombre_e, gran, comp)]
                print(f"{nombre_e:<34}{gran:<7}{nombre_c:<13}"
                      f"{r['ventilador'][0]:>11.2f}"
                      f"{r['luz_artificial'][0]:>11.2f}")
    print()
    print("Diferencias |máx-mín - máx-producto| en el ventilador, "
          "por granularidad:")
    for gran, nombre_g in GRANULARIDADES:
        difs = []
        for nombre_e, _ in ESCENARIOS:
            a = resultados[(nombre_e, gran, "min")]["ventilador"][0]
            b = resultados[(nombre_e, gran, "producto")]["ventilador"][0]
            difs.append(abs(a - b))
        print(f"  Granularidad {nombre_g} ({gran}): "
              f"diferencia media = {np.mean(difs):.2f} puntos, "
              f"máxima = {np.max(difs):.2f} puntos")


# ----------------------------------------------------------------------
# Gráficas
# ----------------------------------------------------------------------
def graficar_funciones_membresia():
    # Funciones de membresía de la temperatura en las 3 granularidades
    fig, ejes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    for eje, (gran, nombre_g) in zip(ejes, GRANULARIDADES):
        var = construir_variables(gran)["temperatura"]
        for nombre, mu in var.conjuntos.items():
            eje.plot(var.universo, mu, label=nombre)
        eje.set_ylabel("Membresía")
        eje.set_title(f"Temperatura — granularidad {nombre_g} "
                      f"({gran} valores lingüísticos)")
        eje.legend(ncol=gran, fontsize=8)
        eje.grid(alpha=0.3)
    ejes[-1].set_xlabel("Temperatura (°C)")
    fig.tight_layout()
    fig.savefig(CARPETA_RESULTADOS / "fig_fm_temperatura_granularidades.png",
                dpi=150)
    plt.close(fig)

    # Funciones de membresía de la humedad en las 3 granularidades
    fig, ejes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    for eje, (gran, nombre_g) in zip(ejes, GRANULARIDADES):
        var = construir_variables(gran)["humedad"]
        for nombre, mu in var.conjuntos.items():
            eje.plot(var.universo, mu, label=nombre)
        eje.set_ylabel("Membresía")
        eje.set_title(f"Humedad relativa — granularidad {nombre_g} "
                      f"({gran} valores lingüísticos)")
        eje.legend(ncol=gran, fontsize=8)
        eje.grid(alpha=0.3)
    ejes[-1].set_xlabel("Humedad relativa (% HR)")
    fig.tight_layout()
    fig.savefig(CARPETA_RESULTADOS / "fig_fm_humedad_granularidades.png",
                dpi=150)
    plt.close(fig)

    # Resto de variables con granularidad media (5 valores)
    var = construir_variables(5)
    fig, ejes = plt.subplots(3, 1, figsize=(9, 8))
    for eje, nombre_var in zip(ejes, ("luz_natural", "ventilador",
                                      "luz_artificial")):
        v = var[nombre_var]
        for nombre, mu in v.conjuntos.items():
            eje.plot(v.universo, mu, label=nombre)
        eje.set_ylabel("Membresía")
        eje.set_title(f"{nombre_var} ({v.unidad}) — granularidad media "
                      f"(5 valores lingüísticos)")
        eje.set_xlabel(f"{nombre_var} ({v.unidad})")
        eje.legend(ncol=5, fontsize=8)
        eje.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CARPETA_RESULTADOS / "fig_fm_variables_granularidad_media.png",
                dpi=150)
    plt.close(fig)


def graficar_superficie_y_curva():
    sistema, _ = construir_sistema(5)
    var = construir_variables(5)
    # Superficie de control del ventilador (temperatura x humedad)
    temps = np.arange(0.0, 40.01, 1.0)
    hums = np.arange(0.0, 100.01, 2.5)
    Z = np.zeros((len(hums), len(temps)))
    for a, h in enumerate(hums):
        for b, t in enumerate(temps):
            salidas, _ = sistema.inferir(
                {"temperatura": t, "humedad": h, "luz_natural": 400.0},
                "min")
            Z[a, b] = salidas["ventilador"][1]
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    T, H = np.meshgrid(temps, hums)
    ax.plot_surface(T, H, Z, cmap="viridis", edgecolor="none")
    ax.set_xlabel("Temperatura (°C)")
    ax.set_ylabel("Humedad (% HR)")
    ax.set_zlabel("Potencia del ventilador (%)")
    ax.set_title("Superficie de control del ventilador\n"
                 "(granularidad media, composición máx-mín)")
    fig.tight_layout()
    fig.savefig(CARPETA_RESULTADOS / "fig_superficie_ventilador.png",
                dpi=150)
    plt.close(fig)

    # Curva de la luz artificial frente a la luz natural
    luces = np.arange(0.0, 1000.01, 10.0)
    salida_min, salida_prod = [], []
    for lux in luces:
        for comp, lista in (("min", salida_min), ("producto", salida_prod)):
            salidas, _ = sistema.inferir(
                {"temperatura": 24.0, "humedad": 50.0, "luz_natural": lux},
                comp)
            lista.append(salidas["luz_artificial"][1])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(luces, salida_min, label="Composición máx-mín")
    ax.plot(luces, salida_prod, label="Composición máx-producto",
            linestyle="--")
    ax.set_xlabel("Luz natural (lux)")
    ax.set_ylabel("Intensidad de la luz artificial (%)")
    ax.set_title("Respuesta del subsistema de iluminación "
                 "(granularidad media)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CARPETA_RESULTADOS / "fig_curva_luz_artificial.png",
                dpi=150)
    plt.close(fig)


def graficar_comparacion(resultados):
    escenarios = [n for n, _ in ESCENARIOS]
    vent_min = [resultados[(e, 5, "min")]["ventilador"][0]
                for e in escenarios]
    vent_prod = [resultados[(e, 5, "producto")]["ventilador"][0]
                 for e in escenarios]
    luz_min = [resultados[(e, 5, "min")]["luz_artificial"][0]
               for e in escenarios]
    luz_prod = [resultados[(e, 5, "producto")]["luz_artificial"][0]
                for e in escenarios]
    x = np.arange(len(escenarios))
    ancho = 0.2
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4.5))
    ejes[0].bar(x - ancho, vent_min, ancho, label="máx-mín")
    ejes[0].bar(x, vent_prod, ancho, label="máx-producto")
    ejes[0].set_title("Potencia del ventilador (%) — granularidad media")
    ejes[0].set_xticks(x)
    ejes[0].set_xticklabels([e.split(".")[0] for e in escenarios])
    ejes[0].legend()
    ejes[0].grid(alpha=0.3, axis="y")
    ejes[1].bar(x - ancho, luz_min, ancho, label="máx-mín")
    ejes[1].bar(x, luz_prod, ancho, label="máx-producto")
    ejes[1].set_title("Intensidad de la luz artificial (%) — "
                      "granularidad media")
    ejes[1].set_xticks(x)
    ejes[1].set_xticklabels([e.split(".")[0] for e in escenarios])
    ejes[1].legend()
    ejes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(CARPETA_RESULTADOS / "fig_comparacion_composiciones.png",
                dpi=150)
    plt.close(fig)


def main():
    print("SISTEMA DE CONFORT INTELIGENTE DE UNA HABITACIÓN")
    print("Aplicación propia en Python — Actividad 7 (Tema 3)")
    print("Entradas: temperatura (°C), humedad (% HR), luz natural (lux)")
    print("Salidas:  potencia del ventilador (%), luz artificial (%)")
    print()
    resultados = ejecutar_casos()
    tabla_comparativa(resultados)
    graficar_funciones_membresia()
    graficar_superficie_y_curva()
    graficar_comparacion(resultados)
    print()
    print("Gráficas generadas en la carpeta de resultados.")


if __name__ == "__main__":
    main()
