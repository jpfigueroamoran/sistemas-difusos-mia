# -*- coding: utf-8 -*-
"""
Sistema difuso de confort y eficiencia energética de una habitación
====================================================================

Proyecto Final — Unidad 5
Asignatura: Sistemas difusos inteligentes (MPIAF0104)
Maestría en Inteligencia Artificial, TecNM — ITS Uruapan
Alumno: Juan Pablo Figueroa Moran (M26040059)

Descripción
-----------
Este programa implementa, desde cero y sin librerías de lógica difusa,
un sistema de inferencia difuso tipo Mamdani que decide, a partir de las
condiciones ambientales de una habitación, dos acciones de control:

  Entradas (sensores)                Salidas (actuadores)
  -------------------------          -------------------------------
  * Temperatura        (°C)     ->   * Potencia de climatización (%)
  * Humedad relativa   (%)      ->   * Intensidad de luz artificial (%)
  * Luz natural        (lux)

El método de inferencia es el clásico de Mamdani:
  1. Fusificación de las entradas con funciones de membresía
     triangulares y trapezoidales.
  2. Evaluación de las 27 reglas de decisión; la fuerza de disparo de
     cada regla es el mínimo (t-norma) de los grados de pertenencia de
     sus antecedentes.
  3. Implicación por recorte (mínimo) de los conjuntos difusos de salida.
  4. Agregación de todas las reglas con el máximo (s-norma).
  5. Defusificación por el método del centroide (centro de gravedad).

Solo se utilizan numpy (cálculo) y matplotlib (gráficas).

Al ejecutarse, el programa:
  * imprime la tabla completa de reglas de decisión (R1–R27),
  * genera las gráficas de las funciones de membresía de las 5 variables,
  * genera las superficies de control del sistema,
  * resuelve y documenta 6 ejemplos de simulación repartidos por el
    espacio de decisión (esquinas y centro), guardando para cada uno
    una gráfica («captura») y un archivo de texto con la traza completa
    (grados de pertenencia, reglas activadas y salidas obtenidas).

Las gráficas y trazas se guardan en la carpeta ../resultados/
"""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")  # Generación de gráficas sin pantalla
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Rutas de salida
# ---------------------------------------------------------------------------
CARPETA_RESULTADOS = Path(__file__).resolve().parent.parent / "resultados"
CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Funciones de membresía
# ---------------------------------------------------------------------------
def triangular(x, a, b, c):
    """Función de membresía triangular con vértices (a, b, c).

    Vale 0 en a, sube linealmente hasta 1 en b y baja hasta 0 en c.
    Admite hombros: si a == b el valor 1 se alcanza desde el extremo
    izquierdo, y si b == c desde el extremo derecho.
    """
    x = np.asarray(x, dtype=float)
    izquierda = np.ones_like(x) if b == a else (x - a) / (b - a)
    derecha = np.ones_like(x) if c == b else (c - x) / (c - b)
    dentro = ((x >= a) & (x <= c)).astype(float)
    return np.clip(np.minimum(izquierda, derecha), 0.0, 1.0) * dentro


def trapezoidal(x, a, b, c, d):
    """Función de membresía trapezoidal con vértices (a, b, c, d).

    Sube de 0 en a hasta 1 en b, se mantiene en 1 entre b y c y baja
    hasta 0 en d. Con a == b o c == d se obtienen los hombros.
    """
    x = np.asarray(x, dtype=float)
    izquierda = np.ones_like(x) if b == a else (x - a) / (b - a)
    derecha = np.ones_like(x) if d == c else (d - x) / (d - c)
    dentro = ((x >= a) & (x <= d)).astype(float)
    return np.clip(np.minimum(np.minimum(izquierda, 1.0), derecha), 0.0, 1.0) * dentro


def evaluar_forma(x, forma):
    """Evalúa una función de membresía definida como (tipo, parámetros)."""
    tipo, parametros = forma
    if tipo == "tri":
        return triangular(x, *parametros)
    if tipo == "trap":
        return trapezoidal(x, *parametros)
    raise ValueError(f"Tipo de función de membresía no reconocido: {tipo}")


# ---------------------------------------------------------------------------
# Definición de las variables del sistema
# ---------------------------------------------------------------------------
# Cada variable declara su universo de discurso (dominio ordinario) y sus
# valores lingüísticos (dominio difuso) con la forma de su función de
# membresía.
VARIABLES = {
    "temperatura": {
        "nombre": "Temperatura",
        "unidad": "°C",
        "universo": (0.0, 40.0),
        "conjuntos": {
            "fría":     ("trap", (0, 0, 10, 20)),
            "templada": ("tri",  (10, 20, 30)),
            "caliente": ("trap", (20, 30, 40, 40)),
        },
    },
    "humedad": {
        "nombre": "Humedad relativa",
        "unidad": "%",
        "universo": (0.0, 100.0),
        "conjuntos": {
            "baja":  ("trap", (0, 0, 30, 50)),
            "media": ("tri",  (30, 50, 70)),
            "alta":  ("trap", (50, 70, 100, 100)),
        },
    },
    "luz_natural": {
        "nombre": "Luz natural",
        "unidad": "lux",
        "universo": (0.0, 1000.0),
        "conjuntos": {
            "oscura":    ("trap", (0, 0, 200, 400)),
            "media":     ("tri",  (200, 500, 800)),
            "brillante": ("trap", (600, 800, 1000, 1000)),
        },
    },
    "climatizacion": {
        "nombre": "Potencia de climatización",
        "unidad": "%",
        "universo": (0.0, 100.0),
        "conjuntos": {
            "baja":  ("tri", (0, 0, 50)),
            "media": ("tri", (25, 50, 75)),
            "alta":  ("tri", (50, 100, 100)),
        },
    },
    "luz_artificial": {
        "nombre": "Intensidad de luz artificial",
        "unidad": "%",
        "universo": (0.0, 100.0),
        "conjuntos": {
            "baja":  ("tri", (0, 0, 50)),
            "media": ("tri", (25, 50, 75)),
            "alta":  ("tri", (50, 100, 100)),
        },
    },
}

ENTRADAS = ["temperatura", "humedad", "luz_natural"]
SALIDAS = ["climatizacion", "luz_artificial"]

# Orden fijo de los valores lingüísticos de cada entrada (de menor a mayor).
ORDEN_VALORES = {
    "temperatura": ["fría", "templada", "caliente"],
    "humedad": ["baja", "media", "alta"],
    "luz_natural": ["oscura", "media", "brillante"],
}


# ---------------------------------------------------------------------------
# Base de reglas de decisión (27 reglas = 3 x 3 x 3)
# ---------------------------------------------------------------------------
def _consecuente_climatizacion(i_temp, i_hum, i_luz):
    """Consecuente de climatización según la lógica de diseño.

    Se asigna una puntuación ponderada a la combinación de antecedentes:
    la temperatura pesa el doble (es el factor dominante del confort
    térmico) y la humedad y la luz solar (ganancia de calor) pesan uno.

        puntuación = 2*temperatura + humedad + luz      (entre 0 y 8)
        0–2 -> baja | 3–5 -> media | 6–8 -> alta
    """
    puntuacion = 2 * i_temp + i_hum + i_luz
    if puntuacion <= 2:
        return "baja"
    if puntuacion <= 5:
        return "media"
    return "alta"


def _consecuente_luz_artificial(i_luz):
    """Consecuente de luz artificial: relación inversa con la luz natural.

    La necesidad de iluminación artificial depende de cuánta luz natural
    entra a la habitación: oscura -> alta, media -> media,
    brillante -> baja (ahorro de energía).
    """
    return {0: "alta", 1: "media", 2: "baja"}[i_luz]


def construir_reglas():
    """Construye la base completa de 27 reglas numeradas R1–R27.

    Cada regla es un diccionario con los antecedentes (un valor
    lingüístico por entrada) y los consecuentes (uno por salida).
    """
    reglas = []
    numero = 0
    for i_t, temp in enumerate(ORDEN_VALORES["temperatura"]):
        for i_h, hum in enumerate(ORDEN_VALORES["humedad"]):
            for i_l, luz in enumerate(ORDEN_VALORES["luz_natural"]):
                numero += 1
                reglas.append(
                    {
                        "numero": numero,
                        "antecedentes": {
                            "temperatura": temp,
                            "humedad": hum,
                            "luz_natural": luz,
                        },
                        "consecuentes": {
                            "climatizacion": _consecuente_climatizacion(i_t, i_h, i_l),
                            "luz_artificial": _consecuente_luz_artificial(i_l),
                        },
                    }
                )
    return reglas


REGLAS = construir_reglas()


def texto_regla(regla):
    """Redacta una regla en formato SI–ENTONCES."""
    a = regla["antecedentes"]
    c = regla["consecuentes"]
    return (
        f"SI temperatura es {a['temperatura']} Y humedad es {a['humedad']} "
        f"Y luz natural es {a['luz_natural']} "
        f"ENTONCES climatización es {c['climatizacion']} "
        f"Y luz artificial es {c['luz_artificial']}"
    )


# ---------------------------------------------------------------------------
# Motor de inferencia Mamdani (máx–mín, defusificación por centroide)
# ---------------------------------------------------------------------------
RESOLUCION_SALIDA = 0.1  # Paso de discretización de las salidas


def fusificar(variable, valor):
    """Grados de pertenencia de un valor numérico a cada conjunto difuso."""
    conjuntos = VARIABLES[variable]["conjuntos"]
    return {
        nombre: float(evaluar_forma(np.array([valor]), forma)[0])
        for nombre, forma in conjuntos.items()
    }


def _centroide(universo, membresia):
    """Centro de gravedad de un conjunto difuso discretizado."""
    denominador = np.sum(membresia)
    if denominador == 0:
        return float(np.mean(universo))
    return float(np.sum(universo * membresia) / denominador)


def inferir(temperatura, humedad, luz_natural):
    """Ejecuta la inferencia Mamdani completa para una lectura de sensores.

    Devuelve un diccionario con:
      * «pertenencias»: grados de pertenencia de cada entrada,
      * «reglas_activas»: lista de (regla, fuerza de disparo) con fuerza > 0,
      * «agregados»: conjunto difuso agregado de cada salida (para graficar),
      * «salidas»: valor numérico defusificado de cada salida.
    """
    valores = {
        "temperatura": float(temperatura),
        "humedad": float(humedad),
        "luz_natural": float(luz_natural),
    }
    pertenencias = {var: fusificar(var, valores[var]) for var in ENTRADAS}

    # Universos discretizados de las salidas y sus funciones de membresía.
    universos = {}
    membresias_salida = {}
    for var in SALIDAS:
        u_min, u_max = VARIABLES[var]["universo"]
        universos[var] = np.arange(u_min, u_max + RESOLUCION_SALIDA, RESOLUCION_SALIDA)
        membresias_salida[var] = {
            nombre: evaluar_forma(universos[var], forma)
            for nombre, forma in VARIABLES[var]["conjuntos"].items()
        }

    agregados = {var: np.zeros_like(universos[var]) for var in SALIDAS}
    reglas_activas = []

    for regla in REGLAS:
        # Fuerza de disparo: t-norma mínimo sobre los antecedentes.
        fuerza = min(
            pertenencias[var][regla["antecedentes"][var]] for var in ENTRADAS
        )
        if fuerza <= 0:
            continue
        reglas_activas.append((regla, fuerza))
        # Implicación por recorte y agregación por máximo, en cada salida.
        for var in SALIDAS:
            conjunto = membresias_salida[var][regla["consecuentes"][var]]
            recortado = np.minimum(conjunto, fuerza)
            agregados[var] = np.maximum(agregados[var], recortado)

    salidas = {
        var: _centroide(universos[var], agregados[var]) for var in SALIDAS
    }
    return {
        "entradas": valores,
        "pertenencias": pertenencias,
        "reglas_activas": reglas_activas,
        "agregados": agregados,
        "universos": universos,
        "salidas": salidas,
    }


# ---------------------------------------------------------------------------
# Gráficas
# ---------------------------------------------------------------------------
def graficar_membresias(variable, archivo):
    """Grafica las funciones de membresía de una variable y guarda el PNG."""
    datos = VARIABLES[variable]
    u_min, u_max = datos["universo"]
    paso = (u_max - u_min) / 1000.0
    x = np.arange(u_min, u_max + paso, paso)
    plt.figure(figsize=(8, 4.2))
    for nombre, forma in datos["conjuntos"].items():
        plt.plot(x, evaluar_forma(x, forma), linewidth=2, label=nombre)
    plt.xlabel(f"{datos['nombre']} ({datos['unidad']})")
    plt.ylabel("Grado de pertenencia μ")
    plt.title(f"Funciones de membresía — {datos['nombre']}")
    plt.ylim(-0.05, 1.1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(CARPETA_RESULTADOS / archivo, dpi=150)
    plt.close()


def graficar_superficies():
    """Superficies de control: salidas del sistema frente a sus entradas."""
    # --- Climatización frente a temperatura y humedad, a tres niveles de luz
    temperaturas = np.arange(0, 41, 1.0)
    humedades = np.arange(0, 101, 2.5)
    fig = plt.figure(figsize=(15, 4.5))
    for panel, luz in enumerate([100, 500, 900], start=1):
        z = np.array(
            [
                [inferir(t, h, luz)["salidas"]["climatizacion"] for t in temperaturas]
                for h in humedades
            ]
        )
        ax = fig.add_subplot(1, 3, panel, projection="3d")
        tt, hh = np.meshgrid(temperaturas, humedades)
        ax.plot_surface(tt, hh, z, cmap="viridis", edgecolor="none", alpha=0.9)
        ax.set_xlabel("Temperatura (°C)")
        ax.set_ylabel("Humedad (%)")
        ax.set_zlabel("Climatización (%)")
        ax.set_zlim(0, 100)
        ax.set_title(f"Luz natural = {luz} lux")
    fig.suptitle("Superficie de control — Potencia de climatización")
    fig.tight_layout()
    fig.savefig(CARPETA_RESULTADOS / "superficie_climatizacion.png", dpi=130)
    plt.close(fig)

    # --- Luz artificial frente a luz natural (su única variable determinante)
    luces = np.arange(0, 1001, 10.0)
    intensidades = [
        inferir(22, 50, luz)["salidas"]["luz_artificial"] for luz in luces
    ]
    plt.figure(figsize=(8, 4.2))
    plt.plot(luces, intensidades, linewidth=2)
    plt.xlabel("Luz natural (lux)")
    plt.ylabel("Intensidad de luz artificial (%)")
    plt.title("Respuesta de la luz artificial frente a la luz natural")
    plt.ylim(-5, 105)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(CARPETA_RESULTADOS / "superficie_luz_artificial.png", dpi=150)
    plt.close()


def graficar_ejemplo(numero, nombre, resultado):
    """«Captura» de un ejemplo: conjuntos agregados y centroide por salida."""
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, var in zip(ejes, SALIDAS):
        x = resultado["universos"][var]
        agregado = resultado["agregados"][var]
        for nombre_conjunto, forma in VARIABLES[var]["conjuntos"].items():
            ax.plot(
                x,
                evaluar_forma(x, forma),
                linewidth=1,
                linestyle="--",
                alpha=0.6,
                label=nombre_conjunto,
            )
        ax.fill_between(x, agregado, alpha=0.45, label="Conjunto agregado")
        valor = resultado["salidas"][var]
        ax.axvline(
            valor, color="red", linewidth=2, label=f"Centroide = {valor:.1f} %"
        )
        ax.set_xlabel(f"{VARIABLES[var]['nombre']} (%)")
        ax.set_ylabel("Grado de pertenencia μ")
        ax.set_title(VARIABLES[var]["nombre"])
        ax.set_ylim(-0.05, 1.1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    e = resultado["entradas"]
    fig.suptitle(
        f"Ejemplo {numero}: {nombre} — "
        f"T = {e['temperatura']:.0f} °C, H = {e['humedad']:.0f} %, "
        f"L = {e['luz_natural']:.0f} lux → "
        f"Climatización = {resultado['salidas']['climatizacion']:.1f} %, "
        f"Luz artificial = {resultado['salidas']['luz_artificial']:.1f} %"
    )
    fig.tight_layout()
    fig.savefig(CARPETA_RESULTADOS / f"ejemplo_{numero}.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Ejemplos de simulación (validación)
# ---------------------------------------------------------------------------
EJEMPLOS = [
    # (nombre, temperatura, humedad, luz natural, explicación esperada)
    (
        "Mañana de invierno, habitación a oscuras",
        8, 35, 20,
        "Hace frío, la humedad es baja-media y casi no entra luz: no se "
        "necesita climatización (baja) y la iluminación artificial debe "
        "trabajar casi al máximo (alta).",
    ),
    (
        "Mediodía de verano, soleado y húmedo",
        35, 85, 900,
        "Calor fuerte, humedad alta y sol intenso (ganancia de calor): "
        "la climatización debe ir al máximo (alta) y la luz artificial "
        "casi no se necesita (baja).",
    ),
    (
        "Tarde templada, condiciones medias (centro del espacio)",
        22, 50, 500,
        "Todos los valores están en la zona central de sus dominios: "
        "ambas salidas deben quedar en valores medios.",
    ),
    (
        "Noche calurosa y seca",
        33, 25, 60,
        "Calor sin sol y con aire seco: la climatización se mantiene "
        "media-alta por la temperatura, pero sin el empuje de la humedad "
        "ni del sol; la luz artificial es alta porque es de noche.",
    ),
    (
        "Mañana fría pero muy luminosa",
        12, 40, 850,
        "Aunque hace frío, el sol entra con fuerza y aporta calor: la "
        "climatización queda baja y la luz artificial también (sobra "
        "luz natural).",
    ),
    (
        "Día templado, húmedo y nublado",
        24, 80, 250,
        "Temperatura agradable pero mucha humedad y poca luz: la "
        "climatización sube a media por la humedad y la luz artificial "
        "se mantiene media-alta por el cielo nublado.",
    ),
]


def ejecutar_ejemplo(numero, nombre, temperatura, humedad, luz, explicacion):
    """Resuelve un ejemplo, guarda su captura y su traza, y lo describe."""
    resultado = inferir(temperatura, humedad, luz)
    graficar_ejemplo(numero, nombre, resultado)

    lineas = []
    lineas.append(f"EJEMPLO {numero}: {nombre}")
    lineas.append("=" * 70)
    e = resultado["entradas"]
    lineas.append(
        f"Entradas: temperatura = {e['temperatura']:.0f} °C, "
        f"humedad = {e['humedad']:.0f} %, luz natural = {e['luz_natural']:.0f} lux"
    )
    lineas.append("")
    lineas.append("Grados de pertenencia de las entradas:")
    for var in ENTRADAS:
        grados = ", ".join(
            f"{c} = {g:.2f}"
            for c, g in resultado["pertenencias"][var].items()
            if g > 0
        )
        lineas.append(f"  {VARIABLES[var]['nombre']}: {grados}")
    lineas.append("")
    lineas.append("Reglas activadas (fuerza de disparo = mínimo de antecedentes):")
    for regla, fuerza in sorted(
        resultado["reglas_activas"], key=lambda par: -par[1]
    ):
        lineas.append(f"  R{regla['numero']} (fuerza {fuerza:.2f}): {texto_regla(regla)}")
    lineas.append("")
    s = resultado["salidas"]
    lineas.append(
        f"Salidas defusificadas (centroide): "
        f"climatización = {s['climatizacion']:.1f} %, "
        f"luz artificial = {s['luz_artificial']:.1f} %"
    )
    lineas.append("")
    lineas.append(f"Interpretación: {explicacion}")

    texto = "\n".join(lineas)
    (CARPETA_RESULTADOS / f"ejemplo_{numero}.txt").write_text(
        texto, encoding="utf-8"
    )
    return texto


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("SISTEMA DIFUSO DE CONFORT Y EFICIENCIA ENERGÉTICA DE UNA HABITACIÓN")
    print("Inferencia Mamdani (máx–mín) con defusificación por centroide")
    print("=" * 70)

    print("\nTABLA DE REGLAS DE DECISIÓN (base completa, 27 reglas)\n")
    print("| Regla | SI temperatura | Y humedad | Y luz natural | "
          "ENTONCES climatización | Y luz artificial |")
    print("|---|---|---|---|---|---|")
    for regla in REGLAS:
        a, c = regla["antecedentes"], regla["consecuentes"]
        print(
            f"| R{regla['numero']} | {a['temperatura']} | {a['humedad']} | "
            f"{a['luz_natural']} | {c['climatizacion']} | {c['luz_artificial']} |"
        )

    print("\nGenerando gráficas de funciones de membresía...")
    graficar_membresias("temperatura", "membresia_temperatura.png")
    graficar_membresias("humedad", "membresia_humedad.png")
    graficar_membresias("luz_natural", "membresia_luz_natural.png")
    graficar_membresias("climatizacion", "membresia_climatizacion.png")
    graficar_membresias("luz_artificial", "membresia_luz_artificial.png")

    print("Generando superficies de control...")
    graficar_superficies()

    print("\nEJEMPLOS DE SIMULACIÓN\n")
    for i, (nombre, t, h, luz, explicacion) in enumerate(EJEMPLOS, start=1):
        texto = ejecutar_ejemplo(i, nombre, t, h, luz, explicacion)
        print(texto)
        print()

    print(f"Archivos generados en: {CARPETA_RESULTADOS}")


if __name__ == "__main__":
    main()
