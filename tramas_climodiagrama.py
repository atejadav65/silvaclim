"""Tramas Walter–Lieth con marcas nativas, también exportables a JPG."""
import altair as alt
import numpy as np
import pandas as pd


def datos_tramas(curvas):
    posiciones = curvas["Posicion"].to_numpy(dtype=float)
    temperatura = curvas["T"].to_numpy(dtype=float)
    precipitacion = curvas["P"].to_numpy(dtype=float)
    p_grafica = curvas["P_grafica"].to_numpy(dtype=float)
    puntos = []
    lineas = []

    # Puntos alternos dentro de la banda seca; no invadir sus curvas límite.
    for columna, x in enumerate(np.arange(0.56, 12.5, 0.15)):
        t = float(np.interp(x, posiciones, temperatura))
        p = float(np.interp(x, posiciones, precipitacion))
        pg = float(np.interp(x, posiciones, p_grafica))
        if p >= 2*t:
            continue
        for y in np.arange((columna % 2)*0.4, max(0.0, t), 0.8):
            if pg + 0.2 < y < t - 0.2:
                puntos.append((float(x), float(y)))

    # Rayas verticales en la banda húmeda hasta 100 mm (altura gráfica 50).
    for x in np.arange(0.57, 12.5, 0.16):
        t = float(np.interp(x, posiciones, temperatura))
        pg = float(np.interp(x, posiciones, p_grafica))
        inferior = max(0.0, t)
        superior = min(50.0, pg)
        if superior > inferior:
            lineas.append((float(x), inferior, superior))

    return (
        pd.DataFrame(puntos, columns=["Posicion", "Altura"], dtype=float),
        pd.DataFrame(lineas, columns=["Posicion", "Desde", "Hasta"], dtype=float),
    )


def crear_tramas(curvas, dominio, eje_x):
    puntos, lineas = datos_tramas(curvas)
    punteado = alt.Chart(puntos).mark_point(
        shape="circle", filled=True, size=6, color="#9c6500", opacity=0.9,
    ).encode(
        x=eje_x,
        y=alt.Y("Altura:Q", scale=alt.Scale(domain=dominio, nice=False), axis=None),
    )
    rayado = alt.Chart(lineas).mark_rule(
        color="#1468a0", strokeWidth=0.75, opacity=0.85,
    ).encode(
        x=eje_x,
        y=alt.Y("Desde:Q", scale=alt.Scale(domain=dominio, nice=False), axis=None),
        y2="Hasta:Q",
    )
    return [punteado, rayado]
