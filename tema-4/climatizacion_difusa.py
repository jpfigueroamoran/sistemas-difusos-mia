# -*- coding: utf-8 -*-
"""
Control difuso de climatización de una habitación
==================================================
Asignatura: Sistemas difusos inteligentes (MPIAF0104) — Unidad 4
Actividades 9 (Mamdani), 10 (Takagi-Sugeno) y 11 (Tsukamoto)

Un solo problema para los tres modelos de inferencia:
  Entradas:  temperatura (°C, 0-40) y humedad relativa (%, 0-100)
  Salida:    potencia de climatización (%, 0-100)
  Reglas:    base completa de 9 reglas (3 valores x 3 valores)

Los tres modelos comparten la fusificación y la base de reglas;
lo único que cambia es la forma de generar la salida:
  - Mamdani:        implicación máx-mín y defusificación por centroide.
  - Takagi-Sugeno:  consecuentes lineales y promedio ponderado.
  - Tsukamoto:      consecuentes monótonos y promedio ponderado de los
                    valores donde cada función alcanza el grado de
                    activación de su regla.

Implementación propia con numpy y matplotlib (sin scikit-fuzzy).
Al ejecutarse, el programa evalúa los casos de prueba, imprime los
resultados, los guarda en ../resultados/ y genera las gráficas.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Generar gráficas sin necesidad de pantalla
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (activa el modo 3D)

# ---------------------------------------------------------------------------
# Rutas de salida (carpeta ../resultados respecto a este archivo)
# ---------------------------------------------------------------------------
DIR_RESULTADOS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "..", "resultados")
os.makedirs(DIR_RESULTADOS, exist_ok=True)


# ---------------------------------------------------------------------------
# Funciones de membresía básicas
# ---------------------------------------------------------------------------
def _pendiente(numerador, denominador, x):
    """Cociente seguro: donde el denominador es 0 (tramo vertical de un
    hombro) devuelve infinito, para que el mínimo con el otro tramo mande."""
    return np.divide(numerador, denominador,
                     out=np.full(np.shape(x), np.inf, dtype=float),
                     where=(denominador != 0))


def trimf(x, a, b, c):
    """Función de membresía triangular con vértices a <= b <= c."""
    x = np.asarray(x, dtype=float)
    izquierda = _pendiente(x - a, b - a, x)
    derecha = _pendiente(c - x, c - b, x)
    return np.clip(np.minimum(izquierda, derecha), 0.0, 1.0) * ((x >= a) & (x <= c))


def trapmf(x, a, b, c, d):
    """Función de membresía trapezoidal con vértices a <= b <= c <= d."""
    x = np.asarray(x, dtype=float)
    izquierda = _pendiente(x - a, b - a, x)
    derecha = _pendiente(d - x, d - c, x)
    return np.clip(np.minimum(izquierda, derecha), 0.0, 1.0) * ((x >= a) & (x <= d))


# ---------------------------------------------------------------------------
# Definición del problema (parte común a los tres modelos)
# ---------------------------------------------------------------------------
# Universos de discurso
U_TEMP = (0.0, 40.0)     # Temperatura en °C
U_HUM = (0.0, 100.0)     # Humedad relativa en %
U_POT = (0.0, 100.0)     # Potencia de climatización en %

# Valores difusos de cada variable (nombre -> función que evalúa la membresía)
def membresias_temperatura(t):
    """Grados de pertenencia de la temperatura a sus 3 valores difusos."""
    return {
        "Fría":     float(trapmf(t, 0, 0, 10, 20)),
        "Templada": float(trimf(t, 10, 20, 30)),
        "Cálida":   float(trapmf(t, 20, 30, 40, 40)),
    }


def membresias_humedad(h):
    """Grados de pertenencia de la humedad a sus 3 valores difusos."""
    return {
        "Seca":     float(trapmf(h, 0, 0, 30, 50)),
        "Moderada": float(trimf(h, 30, 50, 70)),
        "Húmeda":   float(trapmf(h, 50, 70, 100, 100)),
    }


# Funciones de membresía de la salida para Mamdani (conjuntos difusos)
def membresia_salida_mamdani(z):
    """Conjuntos difusos de la potencia (para graficar y para Mamdani)."""
    return {
        "Baja":  trimf(z, 0, 0, 50),
        "Media": trimf(z, 25, 50, 75),
        "Alta":  trimf(z, 50, 100, 100),
    }


# Funciones de membresía de la salida para Tsukamoto (MONÓTONAS)
# Baja es decreciente; Media y Alta son crecientes. Cada una es invertible,
# que es exactamente lo que el modelo de Tsukamoto requiere.
def membresia_salida_tsukamoto(z):
    z = np.asarray(z, dtype=float)
    return {
        "Baja":  np.where((z >= 0) & (z <= 50), 1.0 - z / 50.0, 0.0),
        "Media": np.where((z >= 25) & (z <= 75), (z - 25.0) / 50.0, 0.0),
        "Alta":  np.where((z >= 50) & (z <= 100), (z - 50.0) / 50.0, 0.0),
    }


def inversa_tsukamoto(etiqueta, alfa):
    """Valor z donde la función monótona de `etiqueta` alcanza el grado alfa."""
    if etiqueta == "Baja":    # decreciente: mu = 1 - z/50  ->  z = 50(1 - alfa)
        return 50.0 * (1.0 - alfa)
    if etiqueta == "Media":   # creciente:  mu = (z-25)/50 ->  z = 25 + 50*alfa
        return 25.0 + 50.0 * alfa
    if etiqueta == "Alta":    # creciente:  mu = (z-50)/50 ->  z = 50 + 50*alfa
        return 50.0 + 50.0 * alfa
    raise ValueError(etiqueta)


# Base de reglas completa (9 reglas): (temperatura, humedad, potencia)
# Criterio: la potencia crece con la incomodidad térmica. En frío se calefacta
# y en calor se refrigera; la humedad alta agrava ambas sensaciones.
REGLAS = [
    ("Fría",     "Seca",     "Media"),
    ("Fría",     "Moderada", "Media"),
    ("Fría",     "Húmeda",   "Alta"),
    ("Templada", "Seca",     "Baja"),
    ("Templada", "Moderada", "Baja"),
    ("Templada", "Húmeda",   "Media"),
    ("Cálida",   "Seca",     "Media"),
    ("Cálida",   "Moderada", "Alta"),
    ("Cálida",   "Húmeda",   "Alta"),
]

# Consecuentes lineales de Takagi-Sugeno: z = a*T + b*H + c (uno por etiqueta)
CONSECUENTES_SUGENO = {
    "Baja":  (0.5, 0.15, 5.0),
    "Media": (0.8, 0.25, 28.0),
    "Alta":  (1.0, 0.35, 38.0),
}


def grados_activacion(t, h):
    """Fusifica las entradas y calcula el grado de activación de cada regla
    con la T-norma mínimo (conjunción de antecedentes)."""
    mt = membresias_temperatura(t)
    mh = membresias_humedad(h)
    return [(min(mt[temp], mh[hum]), temp, hum, pot)
            for (temp, hum, pot) in REGLAS], mt, mh


# ---------------------------------------------------------------------------
# Modelo 1: Mamdani (implicación máx-mín, defusificación por centroide)
# ---------------------------------------------------------------------------
def mamdani(t, h, z=None, devolver_agregado=False):
    if z is None:
        z = np.arange(0.0, 100.0 + 1e-9, 0.1)
    activaciones, _, _ = grados_activacion(t, h)
    conjuntos = membresia_salida_mamdani(z)
    # Implicación: cada conjunto de salida se recorta a la altura del grado
    # de activación de su regla (mínimo). Agregación: máximo de los recortes.
    agregado = np.zeros_like(z)
    for alfa, _, _, pot in activaciones:
        if alfa > 0:
            agregado = np.maximum(agregado, np.minimum(alfa, conjuntos[pot]))
    # Defusificación por centroide (centro de gravedad del área agregada)
    denominador = np.sum(agregado)
    salida = float(np.sum(z * agregado) / denominador) if denominador > 0 else 0.0
    if devolver_agregado:
        return salida, z, agregado, activaciones
    return salida


# ---------------------------------------------------------------------------
# Modelo 2: Takagi-Sugeno (consecuentes lineales, promedio ponderado)
# ---------------------------------------------------------------------------
def sugeno(t, h):
    activaciones, _, _ = grados_activacion(t, h)
    numerador = 0.0
    denominador = 0.0
    detalle = []
    for alfa, _, _, pot in activaciones:
        a, b, c = CONSECUENTES_SUGENO[pot]
        z_i = a * t + b * h + c               # Función lineal de las entradas
        z_i = float(np.clip(z_i, 0.0, 100.0))  # Se limita al universo de salida
        detalle.append((alfa, pot, z_i))
        numerador += alfa * z_i
        denominador += alfa
    salida = numerador / denominador if denominador > 0 else 0.0
    return float(salida), detalle


# ---------------------------------------------------------------------------
# Modelo 3: Tsukamoto (consecuentes monótonos, promedio ponderado)
# ---------------------------------------------------------------------------
def tsukamoto(t, h):
    activaciones, _, _ = grados_activacion(t, h)
    numerador = 0.0
    denominador = 0.0
    detalle = []
    for alfa, _, _, pot in activaciones:
        if alfa > 0:
            z_i = inversa_tsukamoto(pot, alfa)  # Valor al nivel alfa de la FM
            detalle.append((alfa, pot, z_i))
            numerador += alfa * z_i
            denominador += alfa
    salida = numerador / denominador if denominador > 0 else 0.0
    return float(salida), detalle


# ---------------------------------------------------------------------------
# Casos de prueba (los mismos para los tres modelos)
# ---------------------------------------------------------------------------
CASOS = [
    ("Caso 1: frío y seco",            8.0,  20.0),
    ("Caso 2: templado y moderado",    21.0, 45.0),
    ("Caso 3: cálido y húmedo",        33.0, 85.0),
    ("Caso 4: frío extremo y húmedo",  2.0,  90.0),
    ("Caso 5: cálido y seco",          36.0, 15.0),
]


# ---------------------------------------------------------------------------
# Gráficas
# ---------------------------------------------------------------------------
def graficar_membresias():
    """Funciones de membresía de las tres variables."""
    t = np.linspace(*U_TEMP, 401)
    plt.figure(figsize=(7, 4))
    plt.plot(t, trapmf(t, 0, 0, 10, 20), label="Fría")
    plt.plot(t, trimf(t, 10, 20, 30), label="Templada")
    plt.plot(t, trapmf(t, 20, 30, 40, 40), label="Cálida")
    plt.xlabel("Temperatura (°C)"); plt.ylabel("Grado de pertenencia")
    plt.title("Funciones de membresía — Temperatura")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(DIR_RESULTADOS, "membresia_temperatura.png"), dpi=150)
    plt.close()

    h = np.linspace(*U_HUM, 401)
    plt.figure(figsize=(7, 4))
    plt.plot(h, trapmf(h, 0, 0, 30, 50), label="Seca")
    plt.plot(h, trimf(h, 30, 50, 70), label="Moderada")
    plt.plot(h, trapmf(h, 50, 70, 100, 100), label="Húmeda")
    plt.xlabel("Humedad relativa (%)"); plt.ylabel("Grado de pertenencia")
    plt.title("Funciones de membresía — Humedad relativa")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(DIR_RESULTADOS, "membresia_humedad.png"), dpi=150)
    plt.close()

    z = np.linspace(*U_POT, 401)
    conjuntos = membresia_salida_mamdani(z)
    plt.figure(figsize=(7, 4))
    for nombre, valores in conjuntos.items():
        plt.plot(z, valores, label=nombre)
    plt.xlabel("Potencia de climatización (%)"); plt.ylabel("Grado de pertenencia")
    plt.title("Funciones de membresía — Potencia (conjuntos para Mamdani)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(DIR_RESULTADOS, "membresia_salida_mamdani.png"), dpi=150)
    plt.close()

    conjuntos_t = membresia_salida_tsukamoto(z)
    plt.figure(figsize=(7, 4))
    for nombre, valores in conjuntos_t.items():
        plt.plot(z, valores, label=nombre)
    plt.xlabel("Potencia de climatización (%)"); plt.ylabel("Grado de pertenencia")
    plt.title("Funciones de membresía — Potencia (monótonas, para Tsukamoto)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(DIR_RESULTADOS, "membresia_salida_tsukamoto.png"), dpi=150)
    plt.close()


def graficar_agregados_mamdani():
    """Conjunto de salida agregado de Mamdani para cada caso de prueba."""
    for i, (nombre, t, h) in enumerate(CASOS, start=1):
        salida, z, agregado, _ = mamdani(t, h, devolver_agregado=True)
        conjuntos = membresia_salida_mamdani(z)
        plt.figure(figsize=(7, 4))
        for etiqueta, valores in conjuntos.items():
            plt.plot(z, valores, "--", alpha=0.5, label=f"FM {etiqueta}")
        plt.fill_between(z, agregado, alpha=0.4, label="Conjunto agregado")
        plt.axvline(salida, color="red", label=f"Centroide = {salida:.2f} %")
        plt.xlabel("Potencia de climatización (%)"); plt.ylabel("Grado de pertenencia")
        plt.title(f"Mamdani — {nombre} (T = {t} °C, H = {h} %)")
        plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
        plt.savefig(os.path.join(DIR_RESULTADOS, f"mamdani_agregado_caso{i}.png"), dpi=150)
        plt.close()


def graficar_superficies():
    """Superficies de control de los tres modelos sobre el plano T x H."""
    temperaturas = np.linspace(0, 40, 41)
    humedades = np.linspace(0, 100, 41)
    TT, HH = np.meshgrid(temperaturas, humedades)
    modelos = [("Mamdani", lambda t, h: mamdani(t, h)),
               ("Takagi-Sugeno", lambda t, h: sugeno(t, h)[0]),
               ("Tsukamoto", lambda t, h: tsukamoto(t, h)[0])]
    for nombre, funcion in modelos:
        ZZ = np.array([[funcion(t, h) for t in temperaturas] for h in humedades])
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(TT, HH, ZZ, cmap="viridis", alpha=0.9)
        ax.set_xlabel("Temperatura (°C)"); ax.set_ylabel("Humedad (%)")
        ax.set_zlabel("Potencia (%)")
        ax.set_title(f"Superficie de control — {nombre}")
        fig.tight_layout()
        archivo = "superficie_" + nombre.lower().replace("-", "_") + ".png"
        fig.savefig(os.path.join(DIR_RESULTADOS, archivo), dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Ejecución principal: evaluación de los casos y guardado de resultados
# ---------------------------------------------------------------------------
def main():
    lineas = []
    lineas.append("=" * 74)
    lineas.append("CONTROL DIFUSO DE CLIMATIZACIÓN — RESULTADOS DE LA SIMULACIÓN")
    lineas.append("Modelos: Mamdani, Takagi-Sugeno y Tsukamoto (mismos casos)")
    lineas.append("=" * 74)

    resumen = []
    for nombre, t, h in CASOS:
        activaciones, mt, mh = grados_activacion(t, h)
        sal_m = mamdani(t, h)
        sal_s, det_s = sugeno(t, h)
        sal_k, det_k = tsukamoto(t, h)
        resumen.append((nombre, t, h, sal_m, sal_s, sal_k))

        lineas.append("")
        lineas.append("-" * 74)
        lineas.append(f"{nombre}:  T = {t} °C,  H = {h} %")
        lineas.append("-" * 74)
        lineas.append("Fusificación:")
        lineas.append("  Temperatura: " + ", ".join(
            f"{k} = {v:.3f}" for k, v in mt.items() if v > 0))
        lineas.append("  Humedad:     " + ", ".join(
            f"{k} = {v:.3f}" for k, v in mh.items() if v > 0))
        lineas.append("Reglas activadas (grado > 0):")
        for num, (alfa, temp, hum, pot) in enumerate(
                [(a, x, y, p) for (a, x, y, p) in activaciones], start=1):
            if alfa > 0:
                lineas.append(f"  R{num}: SI temperatura es {temp} Y humedad es "
                              f"{hum} ENTONCES potencia es {pot}  (alfa = {alfa:.3f})")
        lineas.append(f"Mamdani:        potencia = {sal_m:.2f} %  (centroide)")
        lineas.append("Takagi-Sugeno:  " + "; ".join(
            f"{pot}: z = {z_i:.2f} (alfa = {alfa:.3f})"
            for alfa, pot, z_i in det_s if alfa > 0))
        lineas.append(f"                potencia = {sal_s:.2f} %  (promedio ponderado)")
        lineas.append("Tsukamoto:      " + "; ".join(
            f"{pot}: z = {z_i:.2f} (alfa = {alfa:.3f})"
            for alfa, pot, z_i in det_k if alfa > 0))
        lineas.append(f"                potencia = {sal_k:.2f} %  (promedio ponderado)")

    lineas.append("")
    lineas.append("=" * 74)
    lineas.append("RESUMEN COMPARATIVO DE SALIDAS (potencia de climatización, %)")
    lineas.append("=" * 74)
    lineas.append(f"{'Caso':34s} {'T':>5s} {'H':>5s} {'Mamdani':>9s} "
                  f"{'Sugeno':>9s} {'Tsukamoto':>10s}")
    for nombre, t, h, sal_m, sal_s, sal_k in resumen:
        lineas.append(f"{nombre:34s} {t:5.1f} {h:5.1f} {sal_m:9.2f} "
                      f"{sal_s:9.2f} {sal_k:10.2f}")

    texto = "\n".join(lineas)
    print(texto)
    with open(os.path.join(DIR_RESULTADOS, "resultados_simulacion.txt"),
              "w", encoding="utf-8") as f:
        f.write(texto + "\n")

    graficar_membresias()
    graficar_agregados_mamdani()
    graficar_superficies()
    print("\nGráficas y resultados guardados en:", DIR_RESULTADOS)


if __name__ == "__main__":
    main()
