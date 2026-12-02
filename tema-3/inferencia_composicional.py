# -*- coding: utf-8 -*-
"""
inferencia_composicional.py
===========================
Actividad 8: simulación del razonamiento difuso mediante reglas
if-then, aplicando la REGLA COMPOSICIONAL DE INFERENCIA de Zadeh
sobre la misma idea del sistema de confort de una habitación.

A diferencia de la Actividad 7 (entradas nítidas), aquí los hechos
también son conjuntos difusos («la temperatura es de unos 31 °C»),
y la conclusión se obtiene componiendo el hecho con la relación
difusa de la regla:  B' = A' ∘ R.

Se cubren los tres casos pedidos:
  (a) una regla con UN antecedente;
  (b) una regla con MÚLTIPLES antecedentes;
  (c) MÚLTIPLES reglas con múltiples antecedentes.

En cada caso se trabaja con la composición máx-mín y, a modo de
comparación, con la variante derivada de la T-norma producto.
Se usa la granularidad baja (3 valores por variable).

Autor: Juan Pablo Figueroa Moran (M26040059)
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from logica_difusa import (triangular, centroide, relacion_mamdani,
                           composicion_max_min)
from sistema_confort import construir_variables, construir_sistema

CARPETA_RESULTADOS = Path(__file__).resolve().parent.parent / "resultados"
CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)

VAR = construir_variables(3)   # granularidad baja: 3 valores por variable


def emparejamiento(mu_hecho, mu_antecedente, tnorm="min"):
    """
    Grado de emparejamiento hecho-antecedente:
      máx-mín:      alfa = sup_x  mín(A'(x), A(x))
      máx-producto: alfa = sup_x (A'(x) · A(x))
    """
    if tnorm == "min":
        return float(np.max(np.minimum(mu_hecho, mu_antecedente)))
    return float(np.max(mu_hecho * mu_antecedente))


def hecho_triangular(universo, a, b, c):
    """Hecho difuso triangular: «aproximadamente b» entre a y c."""
    return triangular(universo, a, b, c)


# ----------------------------------------------------------------------
# Hechos difusos usados en los tres escenarios
# ----------------------------------------------------------------------
# (a) «La luz natural es más bien escasa»: triángulo con pico en 150 lux.
HECHO_LUZ = hecho_triangular(VAR["luz_natural"].universo, 50, 150, 250)
# (b) y (c) «temperatura de unos 31 °C» y «humedad de unos 75 %».
HECHO_TEMP = hecho_triangular(VAR["temperatura"].universo, 27, 31, 35)
HECHO_HUM = hecho_triangular(VAR["humedad"].universo, 65, 75, 85)


def escenario_a():
    """(a) Una regla con un antecedente, composición explícita A' ∘ R."""
    print("-" * 78)
    print("ESCENARIO (a): UNA REGLA CON UN ANTECEDENTE")
    print("-" * 78)
    print("Regla: SI luz_natural es oscura ENTONCES luz_artificial es alta")
    print("Hecho: la luz natural es más bien escasa "
          "(conjunto difuso triangular con pico en 150 lux, base 50–250)")
    var_luz = VAR["luz_natural"]
    var_art = VAR["luz_artificial"]
    mu_a = var_luz.conjuntos["oscura"]
    mu_b = var_art.conjuntos["alta"]
    # Relación difusa de la regla (implicación de Mamdani) y composición
    # sup-mín del hecho con la relación: B' = A' ∘ R.
    relacion = relacion_mamdani(mu_a, mu_b)
    mu_resultado = composicion_max_min(HECHO_LUZ, relacion)
    alfa = emparejamiento(HECHO_LUZ, mu_a, "min")
    valor = centroide(var_art.universo, mu_resultado)
    print(f"Grado de emparejamiento hecho-antecedente (alfa): {alfa:.3f}")
    print("Conclusión B': conjunto difuso sobre la luz artificial, "
          f"equivalente al consecuente «alta» recortado a {alfa:.3f}.")
    print(f"Valor defusificado (centroide): luz_artificial = "
          f"{valor:.2f} %")
    print("Decisión textual: encender la luz artificial a una "
          "intensidad alta.")
    print()
    return var_art.universo, mu_resultado, mu_b


def escenario_b():
    """(b) Una regla con múltiples antecedentes."""
    print("-" * 78)
    print("ESCENARIO (b): UNA REGLA CON MÚLTIPLES ANTECEDENTES")
    print("-" * 78)
    print("Regla: SI temperatura es caliente Y humedad es húmeda "
          "ENTONCES ventilador es alta")
    print("Hechos: temperatura de unos 31 °C (triángulo 27–35) y "
          "humedad de unos 75 % (triángulo 65–85)")
    var_vent = VAR["ventilador"]
    mu_b = var_vent.conjuntos["alta"]
    resultados = {}
    for tnorm, nombre in (("min", "máx-mín"), ("producto", "máx-producto")):
        alfa_t = emparejamiento(HECHO_TEMP,
                                VAR["temperatura"].conjuntos["caliente"],
                                tnorm)
        alfa_h = emparejamiento(HECHO_HUM,
                                VAR["humedad"].conjuntos["húmeda"],
                                tnorm)
        if tnorm == "min":
            disparo = min(alfa_t, alfa_h)
            mu_resultado = np.minimum(disparo, mu_b)
        else:
            disparo = alfa_t * alfa_h
            mu_resultado = disparo * mu_b
        valor = centroide(var_vent.universo, mu_resultado)
        resultados[nombre] = (mu_resultado, valor)
        print(f"[{nombre}] emparejamiento temperatura = {alfa_t:.3f}, "
              f"humedad = {alfa_h:.3f} -> grado de activación de la "
              f"regla = {disparo:.3f}")
        print(f"[{nombre}] conclusión defusificada: ventilador = "
              f"{valor:.2f} %")
    print("Decisión textual: poner el ventilador a potencia alta "
          "(81.26 % con máx-mín y 83.34 % con máx-producto).")
    print()
    return var_vent.universo, resultados, mu_b


def escenario_c():
    """(c) Múltiples reglas con múltiples antecedentes (base completa)."""
    print("-" * 78)
    print("ESCENARIO (c): MÚLTIPLES REGLAS CON MÚLTIPLES ANTECEDENTES")
    print("-" * 78)
    print("Base completa del subsistema de clima (9 reglas, granularidad "
          "baja) con los mismos hechos difusos del escenario (b).")
    sistema, _ = construir_sistema(3)
    reglas_clima = [r for r in sistema.reglas
                    if r.consec_var == "ventilador"]
    var_vent = VAR["ventilador"]
    hechos = {"temperatura": HECHO_TEMP, "humedad": HECHO_HUM}
    resultados = {}
    for tnorm, nombre in (("min", "máx-mín"), ("producto", "máx-producto")):
        agregado = np.zeros_like(var_vent.universo)
        print(f"[{nombre}] activación por regla:")
        for regla in reglas_clima:
            alfas = []
            for var, val in regla.antecedentes.items():
                mu_ant = VAR[var].conjuntos[val]
                alfas.append(emparejamiento(hechos[var], mu_ant, tnorm))
            if tnorm == "min":
                disparo = min(alfas)
                aporte = np.minimum(
                    disparo, var_vent.conjuntos[regla.consec_valor])
            else:
                disparo = alfas[0] * alfas[1]
                aporte = disparo * var_vent.conjuntos[regla.consec_valor]
            agregado = np.maximum(agregado, aporte)
            print(f"   {regla.texto():<72} activación = {disparo:.3f}")
        valor = centroide(var_vent.universo, agregado)
        resultados[nombre] = (agregado, valor)
        print(f"[{nombre}] conjunto agregado defusificado: "
              f"ventilador = {valor:.2f} %")
    # Comparación: las mismas magnitudes como entradas nítidas (Act. 7)
    salidas, _ = sistema.inferir(
        {"temperatura": 31.0, "humedad": 75.0, "luz_natural": 400.0},
        "min")
    print("Comparación con entradas nítidas (31 °C, 75 %) en el motor "
          f"de Mamdani de la Actividad 7: ventilador = "
          f"{salidas['ventilador'][1]:.2f} %")
    print("Decisión textual: el conjunto agregado se defusifica en "
          "una potencia media-alta (56.97 % con máx-mín y 60.27 % con "
          "máx-producto), porque los hechos difusos también emparejan "
          "parcialmente con «templada» y «normal»; el resultado casi "
          "coincide con el de Mamdani con entradas nítidas en los "
          "valores centrales de los hechos (56.39 %).")
    print()
    return var_vent.universo, resultados


def graficar(uni_a, res_a, mu_b_a, uni_b, res_b, uni_c, res_c):
    fig, ejes = plt.subplots(1, 3, figsize=(13, 4.2))
    ejes[0].plot(uni_a, mu_b_a, "--", color="gray",
                 label="Consecuente «alta»")
    ejes[0].fill_between(uni_a, res_a, alpha=0.5,
                         label="Conclusión B' (máx-mín)")
    ejes[0].set_title("(a) Un antecedente\nLuz artificial (%)")
    ejes[0].set_xlabel("Luz artificial (%)")
    ejes[0].set_ylabel("Membresía")
    ejes[0].legend(fontsize=8)
    ejes[0].grid(alpha=0.3)
    for nombre, (mu, _) in res_b.items():
        ejes[1].plot(uni_b, mu,
                     label=f"B' {nombre}")
    ejes[1].set_title("(b) Múltiples antecedentes\nVentilador (%)")
    ejes[1].set_xlabel("Ventilador (%)")
    ejes[1].legend(fontsize=8)
    ejes[1].grid(alpha=0.3)
    for nombre, (mu, _) in res_c.items():
        ejes[2].plot(uni_c, mu, label=f"Agregado {nombre}")
    ejes[2].set_title("(c) Múltiples reglas\nVentilador (%)")
    ejes[2].set_xlabel("Ventilador (%)")
    ejes[2].legend(fontsize=8)
    ejes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CARPETA_RESULTADOS /
                "fig_act8_inferencia_composicional.png", dpi=150)
    plt.close(fig)


def main():
    print("=" * 78)
    print("ACTIVIDAD 8 — INFERENCIA COMPOSICIONAL SOBRE REGLAS IF-THEN")
    print("Sistema de confort inteligente de una habitación "
          "(granularidad baja)")
    print("=" * 78)
    uni_a, res_a, mu_b_a = escenario_a()
    uni_b, res_b, _ = escenario_b()
    uni_c, res_c = escenario_c()
    graficar(uni_a, res_a, mu_b_a, uni_b, res_b, uni_c, res_c)
    print("Gráfica generada: fig_act8_inferencia_composicional.png")


if __name__ == "__main__":
    main()
