"""
Suite de análisis estructural plano: VIGAS y CERCHAS isostáticas (Streamlit)
Vigas: sumatorias de fuerzas y momentos. Cerchas: método matricial.
Archivo único: cada módulo lee su propio .txt (viga.txt o cercha.txt).

Ejecutar:  python -m streamlit run ABP_2.py

Unidades: longitudes en m, fuerzas en kN, momentos en kN·m.
Convención: cargas y reacciones positivas en +X (derecha) y +Y (arriba).
Fuerza de barra positiva = tracción.

----------------------------------------------------------------------
APOYOS (se reconocen automáticamente desde el .txt)
----------------------------------------------------------------------
  Articulación (pasador): restringe X e Y  -> 2 reacciones (Rx, Ry)
  Rodillo:                restringe una sola dirección -> 1 reacción

  cercha.txt : ApoyoX=1 y ApoyoY=1 -> articulación
               solo ApoyoY=1       -> rodillo vertical (reacción Ry)
               solo ApoyoX=1       -> rodillo horizontal (reacción Rx)
  viga.txt   : filas opcionales ARTICULACION y RODILLO con su posición x.
               Si no se escriben, se asume articulación en x = 0 y
               rodillo en x = L (plantilla original del taller).

----------------------------------------------------------------------
CARGAS INCLINADAS (el programa las descompone en componentes X e Y)
----------------------------------------------------------------------
  viga.txt   : 5.ª columna opcional ANGULO_GRAD (ángulo θ medido desde +X,
               antihorario).  Px = P·cos θ,  Py = P·sin θ.
               Sin ángulo se asume θ = 90° (carga vertical, plantilla original):
               P = -20 sin ángulo equivale a 20 kN hacia abajo.
  cercha.txt : la carga ya se escribe por componentes Cx_kN y Cy_kN; el
               programa muestra su magnitud y ángulo y la dibuja descompuesta.

Formato de viga.txt (contrato del taller + extensiones opcionales):
TIPO MAGNITUD_kN X_INICIO_m X_FIN_m ANGULO_GRAD
LUZ 15.0 0.0 0.0
ARTICULACION 0.0 0.0 0.0
RODILLO 0.0 15.0 15.0
PUNTUAL -20.0 5.0 5.0
PUNTUAL 10.0 8.0 8.0 240
DISTRIBUIDA -10.0 0.0 15.0

Formato de cercha.txt (contrato del taller):
*NUDOS
NUDO X_m Y_m Cx_kN Cy_kN ApoyoX ApoyoY
1 0.0 0.0 0.0 0.0 1 1
...
*BARRAS
BARRA N1 N2
1 1 2
...
"""

import math
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Ellipse


TOL_CERO = 1e-7      # esfuerzos y reacciones menores a esto se muestran como 0
TOL_EQUIL = 1e-6     # tolerancia de las sumatorias ΣFx, ΣFy, ΣM
COND_MAX = 1e12      # número de condición máximo para considerar estable

ENCAB = {
    "NUDOS": ["NUDO", "X_M", "Y_M", "CX_KN", "CY_KN", "APOYOX", "APOYOY"],
    "BARRAS": ["BARRA", "N1", "N2"],
}


# ======================================================================
# DIBUJO DE APOYOS (común a vigas y cerchas)
# ======================================================================
def dibujar_apoyo(ax, x, y, tipo, d=(0.0, 1.0), s=0.1, kx=1.0, ky=1.0):
    """Dibuja un apoyo con la punta en el nudo (x, y).

    tipo : "articulacion" (triángulo + suelo rayado) o "rodillo"
           (triángulo + dos ruedas + suelo).
    d    : dirección desde la base del apoyo hacia el nudo, es decir, la
           dirección que el apoyo RESTRINGE. (0,1) = apoyo debajo del nudo;
           (1,0) = apoyo a la izquierda del nudo; (-1,0) = a la derecha.
    s    : tamaño del apoyo en unidades del gráfico.
    kx,ky: factores de escala cuando los ejes no tienen la misma escala.
    """
    u = np.array(d, dtype=float)
    u /= np.hypot(*u)
    v = np.array([-u[1], u[0]])
    h = 1.4 * s

    def P(a, b):  # a: a lo largo de u (negativo = alejándose del nudo), b: a lo largo de v
        off = a * u + b * v
        return (x + off[0] * kx, y + off[1] * ky)

    color = "orange" if tipo == "articulacion" else "gold"
    ax.add_patch(Polygon([P(0, 0), P(-h, -s), P(-h, s)], closed=True,
                         fc=color, ec="black", lw=1.2, zorder=4))
    base = -h
    if tipo == "rodillo":
        r = 0.36 * s
        for b in (-0.6 * s, 0.6 * s):
            ax.add_patch(Ellipse(P(-h - r, b), 2 * r * kx, 2 * r * ky,
                                 fc="white", ec="black", lw=1.2, zorder=4))
        base = -h - 2 * r
    g1, g2 = P(base, -1.4 * s), P(base, 1.4 * s)
    ax.plot([g1[0], g2[0]], [g1[1], g2[1]], color="black", lw=1.6, zorder=4)
    for b in np.linspace(-1.2 * s, 1.4 * s, 6):
        p1, p2 = P(base, b), P(base - 0.45 * s, b - 0.35 * s)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="black", lw=0.8, zorder=4)


# ======================================================================
# MÓDULO 2: CERCHAS (método matricial)
# ======================================================================

# ----------------------------------------------------------------------
# 1. LECTURA Y VALIDACIÓN DEL ARCHIVO
# ----------------------------------------------------------------------
def _es_numero(txt):
    try:
        float(txt.replace(",", "."))
        return True
    except ValueError:
        return False


def leer_cercha(texto):
    """Separa *NUDOS y *BARRAS y valida los datos. Lanza ValueError si hay un error."""
    seccion = None
    filas = {"NUDOS": [], "BARRAS": []}
    primera = {"NUDOS": True, "BARRAS": True}
    encabezado = {"NUDOS": None, "BARRAS": None}
    avisos = []

    for n_lin, linea in enumerate(texto.splitlines(), start=1):
        linea = linea.strip()
        if not linea or linea.startswith("#"):
            continue
        if linea.startswith("*"):
            etiqueta = linea[1:].strip().upper()
            if etiqueta not in filas:
                raise ValueError(f"Línea {n_lin}: etiqueta desconocida '{linea}'. "
                                 "Solo se permiten *NUDOS y *BARRAS.")
            seccion = etiqueta
            primera[seccion] = True
            continue
        if seccion is None:
            raise ValueError(f"Línea {n_lin}: hay datos antes de la etiqueta *NUDOS o *BARRAS.")
        tokens = linea.split()
        # la primera línea de cada sección es el encabezado (no depende de sus nombres)
        if primera[seccion] and not _es_numero(tokens[0]):
            primera[seccion] = False
            encabezado[seccion] = [t.upper() for t in tokens]
            continue
        primera[seccion] = False
        if not all(_es_numero(t) for t in tokens):
            raise ValueError(f"Línea {n_lin}: hay valores no numéricos: '{linea}'.")
        valores = [float(t.replace(",", ".")) for t in tokens]
        if not all(math.isfinite(v) for v in valores):
            raise ValueError(f"Línea {n_lin}: hay valores no finitos (nan o inf).")
        filas[seccion].append((n_lin, valores))

    if not filas["NUDOS"]:
        raise ValueError("No se encontró la sección *NUDOS o está vacía.")
    if not filas["BARRAS"]:
        raise ValueError("No se encontró la sección *BARRAS o está vacía.")

    # --- orden de columnas según los encabezados ---
    for sec in ("NUDOS", "BARRAS"):
        esperado, leido = ENCAB[sec], encabezado[sec]
        if leido is None:
            avisos.append(f"La sección *{sec} no tiene línea de encabezado: se asume el orden "
                          f"{' '.join(esperado)}.")
        elif leido == esperado:
            continue
        elif sorted(leido) == sorted(esperado):
            raise ValueError(
                f"Las columnas de *{sec} están en otro orden. Se leyó: {' '.join(leido)}. "
                f"Debe ser: {' '.join(esperado)}. Reordénalas para no obtener resultados erróneos.")
        else:
            avisos.append(f"El encabezado de *{sec} ({' '.join(leido)}) no coincide con el esperado "
                          f"({' '.join(esperado)}). Se leerá por posición de columna: verifica el orden.")

    # --- nudos ---
    ids_nudo = []
    nudos = []
    for n_lin, v in filas["NUDOS"]:
        if len(v) != 7:
            raise ValueError(f"Línea {n_lin}: cada nudo necesita 7 columnas "
                             "(NUDO X Y Cx Cy ApoyoX ApoyoY).")
        if v[0] != int(v[0]):
            raise ValueError(f"Línea {n_lin}: el número de nudo debe ser entero.")
        if v[5] not in (0, 1) or v[6] not in (0, 1):
            raise ValueError(f"Línea {n_lin}: ApoyoX y ApoyoY (últimas 2 columnas) solo pueden ser "
                             "0 o 1. Posible causa: columnas mal ordenadas.")
        ids_nudo.append(int(v[0]))
        nudos.append(v)
    if len(set(ids_nudo)) != len(ids_nudo):
        raise ValueError("Hay números de nudo repetidos.")
    if len(nudos) < 2:
        raise ValueError("Se necesitan al menos 2 nudos.")
    nudos = np.array(nudos, dtype=float)
    indice = {nid: k for k, nid in enumerate(ids_nudo)}

    if not np.any(nudos[:, 5:7] == 1):
        avisos.append("Ningún nudo tiene apoyo (ApoyoX = ApoyoY = 0 en todos): la cercha no "
                      "está sujeta.")

    # --- barras ---
    barras = []
    vistos = set()
    ids_barra = set()
    for n_lin, v in filas["BARRAS"]:
        if len(v) != 3:
            raise ValueError(f"Línea {n_lin}: cada barra necesita 3 columnas (BARRA N1 N2).")
        bid, n1, n2 = int(v[0]), int(v[1]), int(v[2])
        if bid in ids_barra:
            raise ValueError(f"Línea {n_lin}: el número de barra {bid} está repetido.")
        ids_barra.add(bid)
        for n in (n1, n2):
            if n not in indice:
                raise ValueError(f"Línea {n_lin}: la barra {bid} usa el nudo {n}, que no existe.")
        if n1 == n2:
            raise ValueError(f"Línea {n_lin}: la barra {bid} une un nudo consigo mismo.")
        par = frozenset((n1, n2))
        if par in vistos:
            raise ValueError(f"Línea {n_lin}: la barra {bid} duplica otra barra ({n1}-{n2}).")
        vistos.add(par)
        p1, p2 = nudos[indice[n1], 1:3], nudos[indice[n2], 1:3]
        if np.hypot(*(p2 - p1)) < 1e-12:
            raise ValueError(f"Línea {n_lin}: la barra {bid} tiene longitud cero.")
        barras.append([bid, n1, n2])
    barras = np.array(barras, dtype=int)

    return nudos, barras, indice, avisos


# ----------------------------------------------------------------------
# Reconocimiento de apoyos y descomposición de cargas en cerchas
# ----------------------------------------------------------------------
def tipo_apoyo_nudo(apx, apy):
    """Devuelve (clave, descripción) del apoyo según ApoyoX y ApoyoY."""
    if apx == 1 and apy == 1:
        return "articulacion", "Articulación (pasador): restringe X e Y"
    if apy == 1:
        return "rodillo_y", "Rodillo: restringe solo Y (reacción vertical)"
    if apx == 1:
        return "rodillo_x", "Rodillo: restringe solo X (reacción horizontal)"
    return None, "Libre"


def tabla_apoyos_cercha(nudos):
    filas = []
    for row in nudos:
        clave, desc = tipo_apoyo_nudo(row[5], row[6])
        if clave is None:
            continue
        reac = {"articulacion": "Rx, Ry", "rodillo_y": "Ry", "rodillo_x": "Rx"}[clave]
        filas.append([int(row[0]), int(row[5]), int(row[6]), desc, reac])
    return pd.DataFrame(filas, columns=["Nodo", "ApoyoX", "ApoyoY", "Tipo de apoyo",
                                        "Reacciones"])


def tabla_cargas_cercha(nudos):
    """Cargas de nudo descompuestas: componentes, magnitud resultante y ángulo."""
    filas = []
    for row in nudos:
        cx, cy = row[3], row[4]
        if cx == 0 and cy == 0:
            continue
        mag = math.hypot(cx, cy)
        ang = math.degrees(math.atan2(cy, cx)) % 360
        if cx != 0 and cy != 0:
            tipo = "Inclinada (se usan Cx y Cy)"
        elif cx != 0:
            tipo = "Horizontal"
        else:
            tipo = "Vertical"
        filas.append([int(row[0]), round(cx, 4), round(cy, 4), round(mag, 4), round(ang, 2), tipo])
    return pd.DataFrame(filas, columns=["Nodo", "Cx (kN)", "Cy (kN)", "|C| (kN)",
                                        "Ángulo desde +X (°)", "Tipo"])


# ----------------------------------------------------------------------
# 2. ANÁLISIS MATRICIAL
# ----------------------------------------------------------------------
def analizar(nudos, barras, indice):
    j = len(nudos)
    m = len(barras)
    r = int(nudos[:, 5].sum() + nudos[:, 6].sum())
    gh = m + r - 2 * j

    res = {"j": j, "m": m, "r": r, "GH": gh, "ok": False}
    if gh > 0:
        res["estado"] = "CERCHA HIPERESTÁTICA (GH > 0): no se resuelve"
        return res
    if gh < 0:
        res["estado"] = "MECANISMO (GH < 0): no se resuelve"
        return res
    res["estado"] = "CERCHA ISOSTÁTICA (GH = 0): se calcula en kN y m"

    # --- matriz de equilibrio A (2j x (m+r)) ---
    n = 2 * j
    A = np.zeros((n, m + r))
    for k, (_, n1, n2) in enumerate(barras):
        a, b = indice[n1], indice[n2]
        dx = nudos[b, 1] - nudos[a, 1]
        dy = nudos[b, 2] - nudos[a, 2]
        L = np.hypot(dx, dy)
        A[2 * a, k] = dx / L
        A[2 * a + 1, k] = dy / L
        A[2 * b, k] = -dx / L
        A[2 * b + 1, k] = -dy / L

    info_react = []  # (id_nudo, "Rx"/"Ry", fila de nudo en la ecuación)
    col = m
    for i in range(j):
        if nudos[i, 5] == 1:
            A[2 * i, col] = 1
            info_react.append((int(nudos[i, 0]), "Rx", i))
            col += 1
        if nudos[i, 6] == 1:
            A[2 * i + 1, col] = 1
            info_react.append((int(nudos[i, 0]), "Ry", i))
            col += 1

    # --- vector de cargas P (ya descompuesto en Cx, Cy) ---
    P = np.zeros(n)
    P[0::2] = nudos[:, 3]
    P[1::2] = nudos[:, 4]

    res.update({"A": A, "P": P})

    # --- estabilidad ---
    det = np.linalg.det(A)
    cond = np.linalg.cond(A)
    res["det"], res["cond"] = det, cond
    if not np.isfinite(cond) or cond > COND_MAX:
        res["estado"] = "MECANISMO IMPROPIO (det ≈ 0): inestabilidad geométrica, no se resuelve"
        return res

    # --- solución A·x = -P ---
    x = np.linalg.solve(A, -P)
    F = x[:m]
    Rs = x[m:]
    res.update({"x": x, "F": F, "Rs": Rs, "info_react": info_react, "ok": True})

    # --- verificación ΣFx, ΣFy, ΣM (momento respecto al origen) ---
    fx = nudos[:, 3].copy()
    fy = nudos[:, 4].copy()
    for val, (_, tipo, i) in zip(Rs, info_react):
        if tipo == "Rx":
            fx[i] += val
        else:
            fy[i] += val
    sfx, sfy = fx.sum(), fy.sum()
    sm = (nudos[:, 1] * fy - nudos[:, 2] * fx).sum()
    res["sumas"] = (sfx, sfy, sm)
    res["cumple"] = max(abs(sfx), abs(sfy), abs(sm)) < TOL_EQUIL
    return res


def limpiar(v):
    return 0.0 if abs(v) < TOL_CERO else float(v)


def tabla_barras(barras, F):
    filas = []
    for (bid, n1, n2), f in zip(barras, F):
        f = limpiar(f)
        tipo = "Cero (0)" if f == 0 else ("Tracción (+)" if f > 0 else "Compresión (-)")
        filas.append([int(bid), int(n1), int(n2), round(f, 4), tipo])
    return pd.DataFrame(filas, columns=["Barra", "Nodo_i", "Nodo_f", "Esfuerzo_N (kN)", "Tipo"])


def tabla_reacciones(info_react, Rs, nudos):
    tipos = {int(row[0]): tipo_apoyo_nudo(row[5], row[6])[0] for row in nudos}
    nombre = {"articulacion": "Articulación", "rodillo_x": "Rodillo (X)", "rodillo_y": "Rodillo (Y)"}
    filas = [[nid, nombre.get(tipos[nid], "-"), tipo, round(limpiar(v), 4)]
             for (nid, tipo, _), v in zip(info_react, Rs)]
    return pd.DataFrame(filas, columns=["Nodo", "Apoyo", "Reacción", "Valor (kN)"])


def tabla_verif(sumas):
    return pd.DataFrame(
        [["ΣFx", limpiar(sumas[0]), "kN"],
         ["ΣFy", limpiar(sumas[1]), "kN"],
         ["ΣM", limpiar(sumas[2]), "kN·m"]],
        columns=["Suma", "Valor", "Unidad"])


# ----------------------------------------------------------------------
# 3. GRÁFICO
# ----------------------------------------------------------------------
def graficar(nudos, barras, indice, F=None, mostrar_cargas=True):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for k, (bid, n1, n2) in enumerate(barras):
        p1, p2 = nudos[indice[n1], 1:3], nudos[indice[n2], 1:3]
        color = "black"
        if F is not None:
            f = limpiar(F[k])
            color = "gray" if f == 0 else ("tab:blue" if f > 0 else "tab:red")
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, lw=2, zorder=2)
        ax.text((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2, f"B{bid}", fontsize=8,
                ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0.5), zorder=3)
    ax.scatter(nudos[:, 1], nudos[:, 2], color="black", zorder=5)

    esc = max(np.ptp(nudos[:, 1]), np.ptp(nudos[:, 2]), 1.0)
    s = 0.03 * esc                      # tamaño de los apoyos
    lc = 0.13 * esc                     # largo de las flechas de carga
    x_medio = nudos[:, 1].mean()

    for row in nudos:
        x, y = row[1], row[2]
        ax.annotate(int(row[0]), (x, y), textcoords="offset points",
                    xytext=(6, 6), fontsize=9, color="darkgreen", weight="bold", zorder=6)

        # --- apoyos reconocidos desde ApoyoX / ApoyoY ---
        clave, _ = tipo_apoyo_nudo(row[5], row[6])
        if clave == "articulacion":
            dibujar_apoyo(ax, x, y, "articulacion", d=(0, 1), s=s)
        elif clave == "rodillo_y":
            dibujar_apoyo(ax, x, y, "rodillo", d=(0, 1), s=s)
        elif clave == "rodillo_x":
            # el rodillo horizontal se dibuja del lado libre de la flecha de carga
            # (o hacia el exterior de la cercha si el nudo no tiene carga horizontal)
            if row[3] > 0:
                d = (-1, 0)
            elif row[3] < 0:
                d = (1, 0)
            else:
                d = (1, 0) if x <= x_medio else (-1, 0)
            dibujar_apoyo(ax, x, y, "rodillo", d=d, s=s)

        # --- cargas: siempre se dibujan por componentes horizontal y vertical ---
        if mostrar_cargas:
            cx, cy = row[3], row[4]
            if cx != 0:
                ax.annotate("", xy=(x, y), xytext=(x - lc * np.sign(cx), y),
                            arrowprops=dict(arrowstyle="-|>", color="purple", lw=1.8), zorder=6)
                ax.text(x - lc * np.sign(cx), y + 0.02 * esc, f"{abs(cx):g} kN",
                        color="purple", fontsize=8, ha="center", va="bottom")
            if cy != 0:
                ax.annotate("", xy=(x, y), xytext=(x, y - lc * np.sign(cy)),
                            arrowprops=dict(arrowstyle="-|>", color="purple", lw=1.8), zorder=6)
                ax.text(x + 0.015 * esc, y - lc * np.sign(cy), f"{abs(cy):g} kN",
                        color="purple", fontsize=8, ha="left", va="center")

    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.plot([], [], marker="^", ls="", color="orange", mec="black", ms=10, label="Articulación")
    ax.plot([], [], marker="o", ls="", color="white", mec="black", ms=7, label="Rodillo")
    if F is not None:
        ax.plot([], [], color="tab:blue", label="Tracción")
        ax.plot([], [], color="tab:red", label="Compresión")
    ax.legend(loc="best", fontsize=8)
    ax.margins(0.15)
    return fig


# ======================================================================
# MÓDULO 1: VIGAS (sumatorias de fuerzas y momentos)
# Una articulación (Ax, Ay) y un rodillo (By) leídos del .txt.
# Cargas inclinadas se descomponen en componentes horizontal y vertical.
# ======================================================================

TIPOS_ARTIC = ("ARTICULACION", "ARTICULACIÓN", "ARTICULADO", "PASADOR")
TIPOS_RODILLO = ("RODILLO",)
TIPOS_CARGA = ("PUNTUAL", "DISTRIBUIDA")
VIGA_TIPOS = ("LUZ",) + TIPOS_CARGA + TIPOS_ARTIC + TIPOS_RODILLO
VIGA_ENCABEZADO = ["TIPO", "MAGNITUD_KN", "X_INICIO_M", "X_FIN_M"]
VIGA_COL_ANGULO = "ANGULO_GRAD"
VIGA_TOL_POS = 1e-9       # tolerancia para comparar posiciones (m)
VIGA_TOL_EQUIL = 1e-9     # tolerancia relativa de ΣFx, ΣFy, ΣM
VIGA_TOL_CERO = 1e-9      # valores menores se muestran como 0


class VigaError(ValueError):
    """Error de datos. 'errores' contiene todos los mensajes detectados."""

    def __init__(self, errores):
        self.errores = list(errores)
        super().__init__("\n".join(self.errores))


# ----------------------------------------------------------------------
# 1. LECTURA Y VALIDACIÓN
# ----------------------------------------------------------------------
def leer_viga(texto):
    """Devuelve (L, cargas, apoyos, avisos). Lanza VigaError con TODOS los errores hallados.

    apoyos = {"articulacion": xA, "rodillo": xB}
    """
    errores, avisos = [], []
    filas = []          # (n_lin, tipo, mag, x1, x2, ang o None)
    encabezado = None
    primera = True

    for n_lin, linea in enumerate(texto.splitlines(), start=1):
        linea = linea.strip()
        if not linea or linea.startswith("#"):
            continue
        tokens = linea.split()
        if primera:
            primera = False
            if tokens[0].upper() not in VIGA_TIPOS:
                encabezado = [t.upper() for t in tokens]
                continue
        if len(tokens) not in (4, 5):
            errores.append(f"Línea {n_lin}: se esperaban 4 columnas "
                           f"(TIPO MAGNITUD_kN X_INICIO_m X_FIN_m) o 5 con ANGULO_GRAD, "
                           f"y hay {len(tokens)}.")
            continue
        tipo = tokens[0].upper()
        if tipo not in VIGA_TIPOS:
            errores.append(f"Línea {n_lin}: TIPO '{tokens[0]}' no reconocido. Se permiten LUZ, "
                           "PUNTUAL, DISTRIBUIDA, ARTICULACION y RODILLO.")
            continue
        try:
            nums = [float(t.replace(",", ".")) for t in tokens[1:]]
        except ValueError:
            errores.append(f"Línea {n_lin}: hay valores no numéricos: '{linea}'.")
            continue
        if not all(math.isfinite(v) for v in nums):
            errores.append(f"Línea {n_lin}: hay valores no finitos (nan o inf).")
            continue
        mag, x1, x2 = nums[:3]
        ang = nums[3] if len(nums) == 4 else None
        if tipo in TIPOS_ARTIC:
            tipo = "ARTICULACION"
        filas.append((n_lin, tipo, mag, x1, x2, ang))

    # --- encabezado ---
    enc_con_ang = VIGA_ENCABEZADO + [VIGA_COL_ANGULO]
    if encabezado is None:
        avisos.append("El archivo no tiene encabezado: se asume el orden "
                      "TIPO MAGNITUD_kN X_INICIO_m X_FIN_m [ANGULO_GRAD].")
    elif encabezado not in (VIGA_ENCABEZADO, enc_con_ang):
        if sorted(encabezado[:4]) == sorted(VIGA_ENCABEZADO) and encabezado[:4] != VIGA_ENCABEZADO:
            errores.append("Las columnas están en otro orden. Se leyó: "
                           f"{' '.join(encabezado)}. Debe ser: {' '.join(VIGA_ENCABEZADO)} "
                           f"[{VIGA_COL_ANGULO}].")
        else:
            avisos.append(f"El encabezado ({' '.join(encabezado)}) no coincide con el esperado "
                          f"({' '.join(VIGA_ENCABEZADO)} [{VIGA_COL_ANGULO}]). "
                          "Se lee por posición: verifica el orden.")

    # --- LUZ ---
    luces = [f for f in filas if f[1] == "LUZ"]
    L = None
    if len(luces) == 0:
        errores.append("Falta la línea LUZ (longitud total de la viga).")
    elif len(luces) > 1:
        errores.append("Hay más de una línea LUZ (líneas "
                       f"{', '.join(str(f[0]) for f in luces)}).")
    else:
        n_lin, _, mag, x1, x2, _ = luces[0]
        if mag <= 0:
            errores.append(f"Línea {n_lin}: la LUZ debe ser mayor que 0 (se leyó {mag}).")
        else:
            L = mag
        if abs(x1) > VIGA_TOL_POS or abs(x2) > VIGA_TOL_POS:
            avisos.append(f"Línea {n_lin}: en LUZ se esperan 0.0 0.0 en X_INICIO y X_FIN; "
                          "esos valores se ignoran.")

    # --- APOYOS: articulación y rodillo ---
    apoyos = None
    artic = [f for f in filas if f[1] == "ARTICULACION"]
    rodil = [f for f in filas if f[1] == "RODILLO"]
    if L is not None:
        pos_ok = True
        for n_lin, tipo, mag, x1, x2, _ in artic + rodil:
            nombre = "ARTICULACION" if tipo == "ARTICULACION" else "RODILLO"
            if abs(x1 - x2) > VIGA_TOL_POS:
                errores.append(f"Línea {n_lin}: el apoyo {nombre} debe tener X_INICIO = X_FIN "
                               f"(se leyó {x1} y {x2}).")
                pos_ok = False
            elif x1 < -VIGA_TOL_POS or x1 > L + VIGA_TOL_POS:
                errores.append(f"Línea {n_lin}: el apoyo {nombre} está fuera de la viga "
                               f"(x = {x1} m, la viga va de 0 a {L} m).")
                pos_ok = False
            if mag != 0:
                avisos.append(f"Línea {n_lin}: en {nombre} la MAGNITUD se ignora (se leyó {mag}).")

        if not artic and not rodil:
            apoyos = {"articulacion": 0.0, "rodillo": L}
            avisos.append("El archivo no define apoyos: se asume ARTICULACION en x = 0 y "
                          f"RODILLO en x = L = {L:g} m.")
        elif len(artic) == 1 and len(rodil) == 1:
            if pos_ok:
                xa, xb = artic[0][3], rodil[0][3]
                if abs(xa - xb) <= VIGA_TOL_POS:
                    errores.append("La articulación y el rodillo están en la misma posición "
                                   f"(x = {xa} m): la viga sería un mecanismo (puede girar).")
                else:
                    apoyos = {"articulacion": xa, "rodillo": xb}
        else:
            na, nr = len(artic), len(rodil)
            if na == 0 and nr >= 1:
                errores.append(f"Hay {nr} rodillo(s) y ninguna articulación: nada restringe el "
                               "desplazamiento horizontal (MECANISMO). Se necesita 1 ARTICULACION "
                               "y 1 RODILLO.")
            elif na >= 1 and nr == 0 and na == 1:
                errores.append("Solo hay una articulación: la viga puede girar alrededor de ella "
                               "(MECANISMO). Agrega un RODILLO.")
            else:
                errores.append(f"Hay {na} articulación(es) y {nr} rodillo(s): la viga no es "
                               "isostática (se requiere exactamente 1 ARTICULACION y 1 RODILLO; "
                               "con más apoyos es HIPERESTÁTICA).")

    # --- cargas (con descomposición de cargas inclinadas) ---
    cargas = []
    vistos = set()
    for n_lin, tipo, mag, x1, x2, ang in filas:
        if tipo not in TIPOS_CARGA:
            continue
        theta = 90.0 if ang is None else ang          # sin ángulo = carga vertical
        c, s_ = math.cos(math.radians(theta)), math.sin(math.radians(theta))
        c = 0.0 if abs(c) < 1e-12 else c
        s_ = 0.0 if abs(s_) < 1e-12 else s_
        comp_x, comp_y = mag * c, mag * s_              # componentes (kN o kN/m)
        if mag == 0:
            avisos.append(f"Línea {n_lin}: la carga {tipo} vale 0 y no aporta.")
        elif comp_y > 0:
            avisos.append(f"Línea {n_lin}: la carga {tipo} tiene componente vertical positiva "
                          "(hacia arriba). Verifica la convención: hacia abajo es negativo.")
        if L is None:
            continue   # sin luz válida no se pueden validar posiciones
        if tipo == "PUNTUAL":
            if abs(x1 - x2) > VIGA_TOL_POS:
                errores.append(f"Línea {n_lin}: la carga PUNTUAL debe tener X_INICIO = X_FIN "
                               f"(se leyó {x1} y {x2}).")
                continue
            if x1 < -VIGA_TOL_POS or x1 > L + VIGA_TOL_POS:
                errores.append(f"Línea {n_lin}: la carga PUNTUAL está fuera de la viga "
                               f"(x = {x1} m, la viga va de 0 a {L} m).")
                continue
            if apoyos and any(abs(x1 - xp) <= VIGA_TOL_POS for xp in apoyos.values()):
                avisos.append(f"Línea {n_lin}: la carga PUNTUAL está sobre un apoyo; "
                              "pasa directo al apoyo.")
            Fx, Fy, xc, ini, fin = comp_x, comp_y, x1, x1, x1
        else:  # DISTRIBUIDA
            if x1 < -VIGA_TOL_POS or x2 > L + VIGA_TOL_POS or x2 < -VIGA_TOL_POS or x1 > L + VIGA_TOL_POS:
                errores.append(f"Línea {n_lin}: el tramo DISTRIBUIDA [{x1}, {x2}] sale de la viga "
                               f"(0 a {L} m).")
                continue
            if x2 - x1 <= VIGA_TOL_POS:
                motivo = "tiene longitud cero" if abs(x2 - x1) <= VIGA_TOL_POS else \
                         "está invertido (X_INICIO mayor que X_FIN)"
                errores.append(f"Línea {n_lin}: el tramo DISTRIBUIDA {motivo} "
                               f"(X_INICIO = {x1}, X_FIN = {x2}).")
                continue
            Fx, Fy, xc, ini, fin = comp_x * (x2 - x1), comp_y * (x2 - x1), (x1 + x2) / 2, x1, x2
        inclinada = ang is not None and comp_x != 0 and comp_y != 0
        if inclinada:
            avisos.append(f"Línea {n_lin}: carga {tipo} inclinada ({mag:g} a {theta:g}°) "
                          f"descompuesta en X = {comp_x:.4f} y Y = {comp_y:.4f} "
                          f"{'kN' if tipo == 'PUNTUAL' else 'kN/m'}.")
        clave = (tipo, mag, x1, x2, theta)
        if clave in vistos:
            avisos.append(f"Línea {n_lin}: la carga {tipo} está repetida exactamente; "
                          "se suma dos veces.")
        vistos.add(clave)
        cargas.append({"tipo": tipo, "mag": mag, "ang": theta, "angulo_dado": ang is not None,
                       "inclinada": inclinada, "cx": comp_x, "cy": comp_y,
                       "x1": ini, "x2": fin, "Fx": Fx, "Fy": Fy, "xc": xc})

    if L is not None and not errores and not cargas:
        errores.append("No hay cargas PUNTUAL ni DISTRIBUIDA en el archivo.")

    if errores:
        raise VigaError(errores)
    return L, cargas, apoyos, avisos


# ----------------------------------------------------------------------
# 2. SOLUCIÓN POR SUMATORIAS
# ----------------------------------------------------------------------
def resolver_viga(L, cargas, apoyos):
    """Articulación en xA (Ax, Ay) y rodillo en xB (By).
    Las componentes horizontales actúan sobre el eje de la viga: no generan momento."""
    xa, xb = apoyos["articulacion"], apoyos["rodillo"]
    SFx = sum(c["Fx"] for c in cargas)                       # resultante horizontal
    SFy = sum(c["Fy"] for c in cargas)                       # resultante vertical
    SMA = sum(c["Fy"] * (c["xc"] - xa) for c in cargas)      # momento de las cargas resp. a A
    By = -SMA / (xb - xa)                                    # ΣM_A = 0
    Ay = -SFy - By                                           # ΣFy = 0
    Ax = -SFx                                                # ΣFx = 0

    sumas = {
        "ΣFx": Ax + SFx,
        "ΣFy": Ay + By + SFy,
        "ΣM": By * (xb - xa) + SMA,      # respecto a la articulación A
    }
    escala = max(1.0, sum(abs(c["Fx"]) + abs(c["Fy"]) for c in cargas) * max(L, 1.0))
    cumple = all(abs(v) < VIGA_TOL_EQUIL * escala for v in sumas.values())
    return {"L": L, "xa": xa, "xb": xb, "Ax": Ax, "Ay": Ay, "By": By,
            "SFx": SFx, "SFy": SFy, "SMA": SMA, "sumas": sumas, "cumple": cumple}


# ----------------------------------------------------------------------
# 3. TABLAS
# ----------------------------------------------------------------------
def _lim_viga(v):
    return 0.0 if abs(v) < VIGA_TOL_CERO else float(v)


def tabla_apoyos_viga(apoyos):
    return pd.DataFrame(
        [["A", "Articulación (pasador)", apoyos["articulacion"], "X e Y", "Ax, Ay"],
         ["B", "Rodillo", apoyos["rodillo"], "Solo Y", "By"]],
        columns=["Apoyo", "Tipo", "x (m)", "Restringe", "Reacciones"])


def tabla_cargas(L, cargas):
    filas = [["LUZ", L, "m", None, 0.0, L, None, None, None, None, None]]
    for c in cargas:
        unidad = "kN" if c["tipo"] == "PUNTUAL" else "kN/m"
        tipo = c["tipo"] + (" (inclinada)" if c["inclinada"] else "")
        filas.append([tipo, c["mag"], unidad, c["ang"], c["x1"], c["x2"],
                      round(_lim_viga(c["cx"]), 6), round(_lim_viga(c["cy"]), 6),
                      round(_lim_viga(c["Fx"]), 6), round(_lim_viga(c["Fy"]), 6),
                      round(c["xc"], 6)])
    return pd.DataFrame(filas, columns=["Tipo", "Magnitud", "Unidad", "Ángulo (°)",
                                        "X_inicio (m)", "X_fin (m)", "Comp. X", "Comp. Y",
                                        "Fx equiv. (kN)", "Fy equiv. (kN)", "Posición (m)"])


def tabla_reacciones_viga(res):
    return pd.DataFrame(
        [[f"Ax (articulación, x = {res['xa']:g} m)", round(_lim_viga(res["Ax"]), 6), "kN"],
         [f"Ay (articulación, x = {res['xa']:g} m)", round(_lim_viga(res["Ay"]), 6), "kN"],
         [f"By (rodillo, x = {res['xb']:g} m)", round(_lim_viga(res["By"]), 6), "kN"]],
        columns=["Reacción", "Valor", "Unidad"])


def tabla_verif_viga(res):
    unidades = {"ΣFx": "kN", "ΣFy": "kN", "ΣM": "kN·m"}
    return pd.DataFrame([[k, _lim_viga(v), unidades[k]] for k, v in res["sumas"].items()],
                        columns=["Suma", "Valor", "Unidad"])


# ----------------------------------------------------------------------
# 4. GRÁFICO
# ----------------------------------------------------------------------
def graficar_viga(L, cargas, apoyos, res):
    """Esquema de la viga con apoyos, cargas descompuestas y reacciones."""
    fig, a1 = plt.subplots(figsize=(10, 4.4))
    fig.subplots_adjust(left=0.03, right=0.98, top=0.90, bottom=0.22)
    YMIN, YMAX = -1.25, 1.65
    a1.set_xlim(-0.08 * L, 1.08 * L)
    a1.set_ylim(YMIN, YMAX)
    a1.set_yticks([])
    a1.set_xlabel("x (m)")
    a1.set_title("Viga, apoyos, cargas (componentes X e Y) y reacciones")

    # factor para que los apoyos no se deformen (ejes con distinta escala)
    bb = a1.get_window_extent()
    kx = (1.16 * L / bb.width) / ((YMAX - YMIN) / bb.height)

    a1.plot([0, L], [0, 0], color="black", lw=4, zorder=3)
    dibujar_apoyo(a1, apoyos["articulacion"], 0, "articulacion", d=(0, 1), s=0.12, kx=kx)
    dibujar_apoyo(a1, apoyos["rodillo"], 0, "rodillo", d=(0, 1), s=0.12, kx=kx)

    esc = max(abs(c["cy"]) for c in cargas) or 1.0
    lh = 0.07 * L                                  # largo de flechas horizontales
    for c in cargas:
        # componente vertical: carga hacia abajo se dibuja ARRIBA de la viga apuntando abajo
        lado = 1 if c["cy"] <= 0 else -1
        h = 0.9 * min(1.0, abs(c["cy"]) / esc + 0.25)
        va = "bottom" if lado > 0 else "top"
        und = "kN" if c["tipo"] == "PUNTUAL" else "kN/m"
        if c["inclinada"]:
            etiqueta = (f"{abs(c['mag']):g} {und} a {c['ang']:g}°\n"
                        f"X: {c['cx']:.2f}  Y: {c['cy']:.2f}")
        elif c["cx"] != 0 and c["cy"] == 0:
            etiqueta = f"{abs(c['cx']):g} {und} (horiz.)"
        else:
            etiqueta = f"{abs(c['cy']):g} {und}"

        if c["tipo"] == "PUNTUAL":
            if c["cy"] != 0:
                a1.annotate("", xy=(c["xc"], 0.05 * lado), xytext=(c["xc"], h * lado),
                            arrowprops=dict(arrowstyle="-|>", color="purple", lw=2), zorder=5)
            if c["cx"] != 0:
                yh = 0.12
                a1.annotate("", xy=(c["xc"], yh), xytext=(c["xc"] - lh * np.sign(c["cx"]), yh),
                            arrowprops=dict(arrowstyle="-|>", color="darkorange", lw=2), zorder=5)
            ytxt = (h + 0.05) * lado if c["cy"] != 0 else 0.22
            a1.text(c["xc"], ytxt, etiqueta, ha="center", fontsize=8,
                    va=va if c["cy"] != 0 else "bottom")
        else:
            hh = h * 0.6
            if c["cy"] != 0:
                a1.fill_between([c["x1"], c["x2"]], 0, hh * lado, color="purple", alpha=0.2)
                for xi in np.linspace(c["x1"], c["x2"],
                                      max(3, int((c["x2"] - c["x1"]) / L * 12) + 1)):
                    a1.annotate("", xy=(xi, 0.05 * lado), xytext=(xi, hh * lado),
                                arrowprops=dict(arrowstyle="-|>", color="purple", lw=1))
            if c["cx"] != 0:
                yh = -0.08
                for xi in np.linspace(c["x1"], c["x2"], 4)[1:]:
                    a1.annotate("", xy=(xi, yh), xytext=(xi - lh * 0.6 * np.sign(c["cx"]), yh),
                                arrowprops=dict(arrowstyle="-|>", color="darkorange", lw=1))
            ytxt = (hh + 0.05) * lado if c["cy"] != 0 else 0.15
            a1.text((c["x1"] + c["x2"]) / 2, ytxt, etiqueta, ha="center", fontsize=8,
                    va=va if c["cy"] != 0 else "bottom")

    a1.text(res["xa"], -0.55,
            f"A (articulación)\nAx = {_lim_viga(res['Ax']):.3f} kN\nAy = {_lim_viga(res['Ay']):.3f} kN",
            ha="center", va="top", color="darkgreen", weight="bold", fontsize=8)
    a1.text(res["xb"], -0.55, f"B (rodillo)\nBy = {_lim_viga(res['By']):.3f} kN",
            ha="center", va="top", color="darkgreen", weight="bold", fontsize=8)
    a1.plot([], [], color="purple", lw=2, label="Componente vertical de carga")
    a1.plot([], [], color="darkorange", lw=2, label="Componente horizontal de carga")
    a1.plot([], [], marker="^", ls="", color="orange", mec="black", ms=9, label="Articulación (A)")
    a1.plot([], [], marker="o", ls="", color="white", mec="black", ms=7, label="Rodillo (B)")
    fig.legend(loc="lower center", ncol=4, fontsize=8, frameon=False)
    return fig


# ======================================================================
# INTERFAZ STREAMLIT
# ======================================================================
EJEMPLO = """*NUDOS
NUDO X_m Y_m Cx_kN Cy_kN ApoyoX ApoyoY
1 0.0 0.0 0.0 0.0 1 1
2 3.0 4.0 0.0 -8.0 0 0
3 6.0 0.0 0.0 0.0 0 1
*BARRAS
BARRA N1 N2
1 1 2
2 2 3
3 1 3
"""


def decodificar(archivo):
    datos = archivo.getvalue()
    try:
        return datos.decode("utf-8-sig")        # quita el BOM que agrega el Bloc de notas
    except UnicodeDecodeError:
        return datos.decode("latin-1")


def modulo_cercha():
    st.header("Cerchas isostáticas: método matricial")
    st.caption("Unidades: longitudes en m, fuerzas en kN, momentos en kN·m. "
               "Fuerza de barra positiva = tracción.")

    with st.sidebar:
        st.header("Datos de entrada")
        archivo = st.file_uploader("Cargar cercha.txt", type=["txt"], key="up_cercha")
        usar_ejemplo = st.checkbox("Usar cercha de ejemplo (3 nudos)", value=False, key="ej_cercha")

    if archivo is not None:
        texto = decodificar(archivo)
    elif usar_ejemplo:
        texto = EJEMPLO
    else:
        st.info("Carga un archivo cercha.txt desde la barra lateral o usa el ejemplo.")
        st.stop()

    with st.expander("1. Datos de entrada (archivo leído)", expanded=False):
        st.code(texto, language="text")
        st.write("Aquí se separan las secciones *NUDOS y *BARRAS y se validan: nudos "
                 "repetidos, nudos inexistentes, barras duplicadas y barras de longitud cero.")

    try:
        nudos, barras, indice, avisos = leer_cercha(texto)
    except ValueError as e:
        st.error(f"Error en el archivo: {e}")
        st.stop()
    for a in avisos:
        st.warning(a)

    st.subheader("Apoyos reconocidos")
    st.write("ApoyoX = 1 y ApoyoY = 1 → articulación (2 reacciones). "
             "Solo una restricción → rodillo (1 reacción).")
    st.dataframe(tabla_apoyos_cercha(nudos), hide_index=True)

    tc = tabla_cargas_cercha(nudos)
    if not tc.empty:
        st.subheader("Cargas en nudos (componentes horizontal y vertical)")
        st.write("Las cargas se trabajan siempre por componentes Cx y Cy; una carga inclinada "
                 "se reconoce cuando ambas son distintas de cero.")
        st.dataframe(tc, hide_index=True)

    res = analizar(nudos, barras, indice)

    st.subheader("2. Conteos y grado de hiperestaticidad")
    st.write("Se cuentan nudos (j), barras (m) y reacciones (r), y se calcula GH = m + r − 2j. "
             "Solo si GH = 0 se resuelve la cercha.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nudos j", res["j"])
    c2.metric("Barras m", res["m"])
    c3.metric("Reacciones r", res["r"])
    c4.metric("GH", res["GH"])
    (st.success if res["GH"] == 0 and "MECANISMO" not in res["estado"] else st.error)(res["estado"])

    st.subheader("Gráfico de la cercha")
    st.write("Geometría con nudos, barras, articulaciones (triángulo naranja), rodillos "
             "(triángulo con ruedas) y cargas descompuestas en horizontal y vertical (flechas "
             "moradas). Si la cercha se resuelve, las barras se colorean según su esfuerzo.")
    st.pyplot(graficar(nudos, barras, indice, res.get("F")))

    if "A" not in res:
        st.warning("Cálculo detenido: no se generan resultados numéricos.")
        st.stop()

    with st.expander("3. Matriz de equilibrio A y vector de cargas P"):
        st.write("A tiene 2j filas y m+r columnas. Cada barra coloca sus cosenos directores "
                 "(+ en el nudo inicial, − en el final) y cada reacción un 1 en su fila.")
        st.dataframe(pd.DataFrame(res["A"]).round(4))
        st.write("Vector P (Cx, Cy por nudo):")
        st.dataframe(pd.DataFrame(res["P"], columns=["P (kN)"]))

    st.subheader("4. Estabilidad y solución")
    st.write("Se resuelve A·x = −P. Si A es singular, la cercha es un mecanismo y se detiene.")
    st.write(f"det(A) = {res['det']:.6g}   |   número de condición = {res['cond']:.4g}")
    if not res["ok"]:
        st.error(res["estado"])
        st.stop()
    st.success("Estable: se resuelve")

    st.subheader("5. Resultados")
    st.markdown("**Esfuerzos internos en barras**")
    tb = tabla_barras(barras, res["F"])
    st.dataframe(tb, hide_index=True)
    st.markdown("**Reacciones en apoyos**")
    tr = tabla_reacciones(res["info_react"], res["Rs"], nudos)
    st.dataframe(tr, hide_index=True)

    st.subheader("6. Verificación ΣFx, ΣFy, ΣM")
    st.write("Se suman cargas y reacciones de todos los nudos. Si el cálculo es correcto, "
             "las tres sumas dan cero.")
    tv = tabla_verif(res["sumas"])
    st.dataframe(tv, hide_index=True)
    if res["cumple"]:
        st.success("ΣFx = 0 kN, ΣFy = 0 kN, ΣM = 0 kN·m: OK")
    else:
        st.error("NO CUMPLE")

    st.download_button("Descargar esfuerzos en barras (CSV)",
                       tb.to_csv(index=False).encode("utf-8"), "esfuerzos_barras.csv")
    st.download_button("Descargar reacciones (CSV)",
                       tr.to_csv(index=False).encode("utf-8"), "reacciones.csv")


EJEMPLO_VIGA = """TIPO MAGNITUD_kN X_INICIO_m X_FIN_m ANGULO_GRAD
LUZ 15.0 0.0 0.0
ARTICULACION 0.0 0.0 0.0
RODILLO 0.0 15.0 15.0
PUNTUAL -20.0 5.0 5.0
PUNTUAL 10.0 10.0 10.0 240
DISTRIBUIDA -10.0 0.0 15.0
"""


def modulo_viga():
    st.header("Vigas: reacciones por sumatorias de fuerzas y momentos")
    st.caption("Unidades: longitudes en m, fuerzas en kN, cargas distribuidas en kN/m, momentos en "
               "kN·m. Una ARTICULACION (Ax, Ay) y un RODILLO (By) leídos del archivo. Cargas hacia "
               "abajo negativas. Cargas inclinadas: 5.ª columna ANGULO_GRAD (desde +X, antihorario).")

    with st.sidebar:
        st.header("Datos de entrada")
        archivo = st.file_uploader("Cargar viga.txt", type=["txt"], key="up_viga")
        usar_ejemplo = st.checkbox("Usar viga de ejemplo", value=False, key="ej_viga")

    if archivo is not None:
        texto = decodificar(archivo)
    elif usar_ejemplo:
        texto = EJEMPLO_VIGA
    else:
        st.info("Carga un archivo viga.txt desde la barra lateral o usa el ejemplo.")
        st.stop()

    with st.expander("1. Datos de entrada (archivo leído)", expanded=False):
        st.code(texto, language="text")
        st.write("Se leen LUZ, ARTICULACION, RODILLO, PUNTUAL y DISTRIBUIDA y se validan: luz "
                 "ausente o repetida, apoyos faltantes, repetidos o fuera de la viga, cargas fuera "
                 "de la viga, tramos invertidos o de longitud cero, tipos desconocidos.")

    try:
        L, cargas, apoyos, avisos = leer_viga(texto)
    except VigaError as e:
        for msg in e.errores:
            st.error(msg)
        st.warning("Cálculo detenido: corrige el archivo.")
        st.stop()
    for a in avisos:
        st.warning(a)
    st.success(f"DATOS VÁLIDOS: luz L = {L:g} m, {len(cargas)} carga(s), articulación en "
               f"x = {apoyos['articulacion']:g} m, rodillo en x = {apoyos['rodillo']:g} m")

    res = resolver_viga(L, cargas, apoyos)

    st.subheader("2. Apoyos reconocidos")
    st.write("La articulación restringe X e Y (Ax, Ay); el rodillo solo restringe Y (By). "
             "Total: 3 reacciones = 3 ecuaciones de equilibrio → viga isostática.")
    st.dataframe(tabla_apoyos_viga(apoyos), hide_index=True)

    st.subheader("3. Cargas descompuestas y equivalentes")
    st.write("Cada carga se descompone en X = P·cos θ e Y = P·sin θ (θ = 90° si no se da ángulo). "
             "Cada distribuida se reemplaza por fuerzas puntuales iguales a w·(x2 − x1) en el "
             "punto medio del tramo.")
    st.dataframe(tabla_cargas(L, cargas), hide_index=True)

    st.subheader("4. Reacciones por sumatorias")
    st.write("ΣM respecto a la articulación A = 0 da By. ΣFy = 0 da Ay. ΣFx = 0 da Ax "
             "(solo la articulación toma la componente horizontal).")
    tr = tabla_reacciones_viga(res)
    st.dataframe(tr, hide_index=True)

    st.subheader("5. Verificación ΣFx, ΣFy, ΣM")
    tv = tabla_verif_viga(res)
    st.dataframe(tv, hide_index=True)
    if res["cumple"]:
        st.success("ΣFx = 0 kN, ΣFy = 0 kN, ΣM = 0 kN·m: OK")
    else:
        st.error("NO CUMPLE")

    st.subheader("Esquema de la viga")
    st.pyplot(graficar_viga(L, cargas, apoyos, res))

    st.download_button("Descargar reacciones (CSV)",
                       tr.to_csv(index=False).encode("utf-8"), "reacciones_viga.csv")


def main():
    st.set_page_config(page_title="Suite de análisis estructural plano", layout="wide")
    st.title("Suite de análisis estructural plano")
    with st.sidebar:
        modulo = st.radio("¿Qué desea resolver?", ["Viga", "Cercha"], key="modulo")
    if modulo == "Viga":
        modulo_viga()
    else:
        modulo_cercha()


if __name__ == "__main__":
    main()
