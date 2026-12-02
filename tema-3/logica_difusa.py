# -*- coding: utf-8 -*-
"""
logica_difusa.py
================
Biblioteca mínima de lógica difusa implementada desde cero (sin
scikit-fuzzy), para el sistema de confort inteligente de una habitación.

Contiene:
  * Funciones de membresía triangular y trapezoidal.
  * Constructor de particiones difusas uniformes (partición de Ruspini:
    los grados de membresía de todos los valores lingüísticos de una
    variable suman 1 en cada punto del universo de discurso).
  * T-normas (mínimo y producto) y S-norma (máximo) para la composición.
  * Defusificación por centroide (centro de gravedad).
  * Inferencia de Mamdani con entradas nítidas (crisp).
  * Inferencia composicional (regla composicional de inferencia de
    Zadeh) con entradas difusas, para uno o varios antecedentes.

Autor: Juan Pablo Figueroa Moran (M26040059)
Asignatura: Sistemas Difusos Inteligentes — Tema 3 (Actividades 7 y 8)
"""

import numpy as np


# ----------------------------------------------------------------------
# Funciones de membresía básicas
# ----------------------------------------------------------------------
def triangular(x, a, b, c):
    """Función de membresía triangular con pies a, c y pico b (a<=b<=c)."""
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x)
    if a < b:
        y = np.where((x > a) & (x <= b), (x - a) / (b - a), y)
    if b < c:
        y = np.where((x > b) & (x < c), (c - x) / (c - b), y)
    y = np.where(x == b, 1.0, y)
    return y


def trapezoidal(x, a, b, c, d):
    """Función trapezoidal: sube de a a b, meseta en [b, c], baja de c a d."""
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x)
    if a < b:
        y = np.where((x > a) & (x < b), (x - a) / (b - a), y)
    y = np.where((x >= b) & (x <= c), 1.0, y)
    if c < d:
        y = np.where((x > c) & (x < d), (d - x) / (d - c), y)
    return y


def particion_uniforme(universo, nombres):
    """
    Construye una partición difusa uniforme sobre `universo`.

    Los picos de los valores lingüísticos se reparten de forma
    equidistante entre el mínimo y el máximo del universo. Los valores
    extremos son «hombros» (valen 1 en el borde) y los intermedios son
    triángulos. El resultado es una partición de Ruspini: en cada punto
    del universo los grados suman exactamente 1.

    Devuelve un dict {nombre_valor: arreglo_de_membresia}.
    """
    universo = np.asarray(universo, dtype=float)
    n = len(nombres)
    picos = np.linspace(universo.min(), universo.max(), n)
    conjuntos = {}
    for i, nombre in enumerate(nombres):
        if n == 1:
            conjuntos[nombre] = np.ones_like(universo)
        elif i == 0:
            # Hombro izquierdo: 1 en el mínimo, 0 en el segundo pico.
            conjuntos[nombre] = trapezoidal(
                universo, universo.min(), universo.min(), picos[0], picos[1])
        elif i == n - 1:
            # Hombro derecho: 0 en el penúltimo pico, 1 en el máximo.
            conjuntos[nombre] = trapezoidal(
                universo, picos[-2], picos[-1], universo.max(), universo.max())
        else:
            conjuntos[nombre] = triangular(
                universo, picos[i - 1], picos[i], picos[i + 1])
    return conjuntos


# ----------------------------------------------------------------------
# Operadores: T-normas, S-norma e implicación
# ----------------------------------------------------------------------
def tnorm_minimo(a, b):
    """T-norma del mínimo (la de la composición máx-mín clásica)."""
    return np.minimum(a, b)


def tnorm_producto(a, b):
    """T-norma del producto algebraico."""
    return np.asarray(a, dtype=float) * np.asarray(b, dtype=float)


def snorm_maximo(a, b):
    """S-norma del máximo (agregación clásica de reglas)."""
    return np.maximum(a, b)


TNORMAS = {"min": tnorm_minimo, "producto": tnorm_producto}


def grado_en_valor(universo, membresia, valor):
    """Grado de membresía de un valor nítido (interpolación lineal)."""
    return float(np.interp(valor, universo, membresia))


def etiqueta_dominante(universo, conjuntos, valor):
    """Valor lingüístico con mayor membresía para un valor nítido."""
    mejor, grado = None, -1.0
    for nombre, mu in conjuntos.items():
        g = grado_en_valor(universo, mu, valor)
        if g > grado:
            mejor, grado = nombre, g
    return mejor, grado


def centroide(universo, membresia):
    """Defusificación por centroide (centro de gravedad del área)."""
    universo = np.asarray(universo, dtype=float)
    membresia = np.asarray(membresia, dtype=float)
    denominador = np.trapz(membresia, universo)
    if denominador <= 0:
        return float("nan")
    numerador = np.trapz(universo * membresia, universo)
    return float(numerador / denominador)


# ----------------------------------------------------------------------
# Variable lingüística
# ----------------------------------------------------------------------
class VariableLinguistica:
    """Una variable con su universo de discurso y sus valores difusos."""

    def __init__(self, nombre, unidad, universo, nombres_valores):
        self.nombre = nombre
        self.unidad = unidad
        self.universo = np.asarray(universo, dtype=float)
        self.conjuntos = particion_uniforme(self.universo, nombres_valores)
        self.nombres = list(nombres_valores)

    def fusificar(self, valor):
        """Devuelve {valor_lingüístico: grado} para una entrada nítida."""
        return {n: grado_en_valor(self.universo, mu, valor)
                for n, mu in self.conjuntos.items()}


# ----------------------------------------------------------------------
# Sistema de Mamdani con entradas nítidas
# ----------------------------------------------------------------------
class Regla:
    """Regla if-then: antecedentes {variable: valor} -> (variable, valor)."""

    def __init__(self, antecedentes, consecuente):
        self.antecedentes = antecedentes      # dict var -> valor lingüístico
        self.consec_var, self.consec_valor = consecuente

    def texto(self):
        ants = " Y ".join(f"{v} es {val}"
                           for v, val in self.antecedentes.items())
        return f"SI {ants} ENTONCES {self.consec_var} es {self.consec_valor}"


class SistemaMamdani:
    """
    Motor de inferencia de Mamdani.

    - Activación de cada regla: T-norma (mín o producto) de los grados
      de los antecedentes.
    - Implicación: recorte (mín) o escalado (producto) del conjunto
      consecuente, según la composición elegida.
    - Agregación de reglas: S-norma máximo.
    - Salida nítida: centroide del conjunto agregado.
    """

    def __init__(self, variables_entrada, variables_salida, reglas):
        self.entradas = variables_entrada    # dict nombre -> Variable
        self.salidas = variables_salida      # dict nombre -> Variable
        self.reglas = reglas                 # lista de Regla

    def inferir(self, valores, composicion="min"):
        """
        valores: {variable_entrada: valor nítido}
        composicion: "min" (máx-mín) o "producto" (máx-producto).
        Devuelve (salidas, activaciones):
          salidas: {var_salida: (conjunto_agregado, valor_centroide)}
          activaciones: lista de grados de disparo de cada regla.
        """
        tnorm = TNORMAS[composicion]
        fusif = {v: var.fusificar(valores[v])
                 for v, var in self.entradas.items()}
        agregados = {v: np.zeros_like(var.universo)
                     for v, var in self.salidas.items()}
        activaciones = []
        for regla in self.reglas:
            grado = 1.0
            for var, val in regla.antecedentes.items():
                grado = tnorm(grado, fusif[var][val])
            activaciones.append(float(grado))
            if grado <= 0:
                continue
            var_sal = self.salidas[regla.consec_var]
            mu_consec = var_sal.conjuntos[regla.consec_valor]
            if composicion == "min":
                aporte = np.minimum(grado, mu_consec)     # recorte
            else:
                aporte = grado * mu_consec                # escalado
            agregados[regla.consec_var] = np.maximum(
                agregados[regla.consec_var], aporte)
        salidas = {}
        for v, var in self.salidas.items():
            salidas[v] = (agregados[v], centroide(var.universo, agregados[v]))
        return salidas, activaciones


# ----------------------------------------------------------------------
# Inferencia composicional (Actividad 8)
# ----------------------------------------------------------------------
def grado_emparejamiento(universo, mu_hecho, mu_antecedente):
    """
    Grado de emparejamiento entre un hecho difuso A' y el antecedente A
    de una regla: alfa = sup_x T(A'(x), A(x)). Es la altura de la
    intersección de ambos conjuntos.
    """
    return float(np.max(tnorm_minimo(mu_hecho, mu_antecedente)))


def composicion_max_min(mu_hecho, relacion):
    """
    Composición sup-mín (máx-mín) de un hecho difuso (vector) con una
    relación difusa (matriz): B'(y) = sup_x mín(A'(x), R(x, y)).
    """
    return np.max(np.minimum(mu_hecho[:, None], relacion), axis=0)


def relacion_mamdani(mu_antecedente, mu_consecuente):
    """Relación difusa de una regla con implicación de Mamdani (mín)."""
    return np.minimum(mu_antecedente[:, None], mu_consecuente[None, :])
