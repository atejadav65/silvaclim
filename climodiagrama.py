"""Climodiagrama para las coordenadas del punto TF seleccionado."""
from pathlib import Path
import csv
import codecs
import hashlib
import math
import re
import unicodedata
from tramas_climodiagrama import crear_tramas

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from io import BytesIO
from PIL import Image
import vl_convert as vlc

@st.cache_data(max_entries=32, show_spinner=False)
def crear_jpg(especificacion):
    png = vlc.vegalite_to_png(especificacion, scale=2)

    with Image.open(BytesIO(png)) as imagen:
        imagen = imagen.convert("RGBA")
        fondo = Image.new("RGB", imagen.size, "white")
        fondo.paste(imagen, mask=imagen.getchannel("A"))

    salida = BytesIO()
    fondo.save(salida, format="JPEG", quality=95)

    return salida.getvalue()

FUENTE_JULIAN = 'malla_UTM_ETRS89_Peninsula_Baleares.csv'
FUENTE_CLIMA = 'DatosTermoPluvimetricos.csv'

MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun",
         "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]


def nombre_normalizado(texto):
    texto = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", texto.lower())


def es_archivo_clima(nombre):
    return nombre_normalizado(Path(nombre).stem) in {
        "datostermopluvimetricos", "datostermopluviometricos",
    }


def localizar_csv(base, nombre_archivo=None):
    # La malla de Julián solo aporta coordenadas, no datos mensuales.
    preferido = nombre_archivo or FUENTE_CLIMA
    for subcarpeta in ("datos", "data"):
        carpeta = Path(base) / subcarpeta
        if carpeta.is_dir():
            for ruta in carpeta.iterdir():
                if ruta.is_file() and ruta.name.casefold() == preferido.casefold():
                    return ruta
    if nombre_archivo is not None:
        raise FileNotFoundError(f"No se encuentra {nombre_archivo} en datos o data.")
    for subcarpeta in ("datos", "data"):
        carpeta = Path(base) / subcarpeta
        if carpeta.is_dir():
            candidatos = sorted(p for p in carpeta.iterdir()
                                if p.is_file() and p.suffix.lower() == ".csv"
                                and es_archivo_clima(p.name))
            if len(candidatos) > 1:
                raise ValueError(f"Hay varios CSV termopluviométricos en {carpeta}.")
            if candidatos:
                return candidatos[0]
    raise FileNotFoundError(
        "Coloca DatosTermoPluvimetricos.csv en la carpeta datos, junto a los otros CSV."
    )


def detectar_codificacion(ruta):
    with Path(ruta).open("rb") as entrada:
        cabecera = entrada.readline()
        muestra = cabecera + entrada.read(1024 * 1024)
    candidatos = []
    for prioridad, codificacion in enumerate(("utf-8-sig", "cp1252", "cp850")):
        try:
            nombres = next(csv.reader([cabecera.decode(codificacion)], delimiter=";"))
            # La cabecera puede ser ASCII aunque los registros contengan tildes.
            codecs.getincrementaldecoder(codificacion)().decode(muestra, final=False)
        except UnicodeDecodeError:
            continue
        puntuacion = sum(nombre_normalizado(n) in {"nombre", "periodo"} for n in nombres)
        candidatos.append((puntuacion, -prioridad, codificacion))
    if not candidatos or max(candidatos)[0] < 1:
        raise ValueError("No se reconoce la codificación de las columnas Código / Período.")
    return max(candidatos)[2]


@st.cache_resource(max_entries=2, show_spinner=False)
def cargar_clima(ruta_texto, modificacion):
    tabla = pd.read_csv(
        ruta_texto, sep=";", encoding=detectar_codificacion(ruta_texto),
        dtype="string", low_memory=False,
    )
    return normalizar_clima(tabla)


def normalizar_clima(tabla):
    tabla = tabla.copy().astype("string")
    alias = {"codigo": "Código", "periodo": "Período", "nombre": "Nombre",
             "x": "X", "y": "Y", "altitud": "Altitud"}
    alias.update({"xetrs89": "X", "yetrs89": "Y", "altitudmdt200": "Altitud"})
    for prefijo in ("T", "P", "TMMC", "TMMF"):
        for numero, mes in enumerate(MESES, start=1):
            alias[nombre_normalizado(f"{prefijo}-{mes}")] = f"{prefijo}{numero}"
            alias[nombre_normalizado(f"{prefijo}{numero}")] = f"{prefijo}{numero}"
    tabla.columns = [alias.get(nombre_normalizado(c), str(c).strip()) for c in tabla.columns]
    if tabla.columns.duplicated().any():
        raise ValueError("El CSV mensual contiene columnas duplicadas tras normalizar los nombres.")
    requeridas = {"Período"}
    requeridas.update(f"{prefijo}{mes}" for prefijo in ("T", "P") for mes in range(1, 13))
    faltan = requeridas - set(tabla.columns)
    if faltan:
        raise ValueError(f"Faltan columnas: {', '.join(sorted(faltan))}")
    tabla["Período"] = tabla["Período"].str.strip().replace("", pd.NA)
    if "Nombre" not in tabla:
        tabla["Nombre"] = "Punto de Julián"
    else:
        tabla["Nombre"] = tabla["Nombre"].str.strip().replace("", pd.NA).fillna("Punto de Julián")
    numericas = [c for c in tabla.columns
                 if c in {"X", "Y", "Altitud"} or re.fullmatch(r"(?:T|P|TMMC|TMMF)(?:[1-9]|1[0-2])", c)]
    for columna in numericas:
        valores = tabla[columna].str.strip().str.replace(",", ".", regex=False)
        tabla[columna] = pd.to_numeric(valores, errors="coerce").astype(float)
    return tabla


def filas_del_punto(tabla, x, y):
    if not {"X", "Y"}.issubset(tabla.columns):
        raise ValueError("La consulta por coordenadas requiere las columnas X e Y.")
    return tabla.loc[(tabla["X"] == float(x)) & (tabla["Y"] == float(y))].copy()


def datos_mensuales(fila):
    datos = pd.DataFrame({
        "Mes": MESES,
        "Numero_mes": range(1, 13),
        "Temperatura_C": [fila[f"T{i}"] for i in range(1, 13)],
        "Precipitacion_mm": [fila[f"P{i}"] for i in range(1, 13)],
    })
    for prefijo in ("TMMC", "TMMF"):
        if all(f"{prefijo}{i}" in fila.index for i in range(1, 13)):
            datos[f"{prefijo}_C"] = [fila[f"{prefijo}{i}"] for i in range(1, 13)]
    tp = datos[["Temperatura_C", "Precipitacion_mm"]].to_numpy(dtype=float)
    if not np.isfinite(tp).all():
        raise ValueError("El registro no tiene los 12 valores válidos de temperatura y precipitación.")
    if (datos["Precipitacion_mm"] < 0).any():
        raise ValueError("El registro contiene precipitaciones negativas.")
    datos["Condicion"] = np.select(
        [datos["Precipitacion_mm"] < 2 * datos["Temperatura_C"],
         datos["Precipitacion_mm"] > 2 * datos["Temperatura_C"]],
        ["Seco (P < 2T)", "Húmedo (P > 2T)"], default="Equilibrio (P = 2T)",
    )
    for columna in ("Código", "Nombre", "X", "Y", "Altitud", "Período"):
        if columna in fila.index:
            datos[columna] = fila[columna]
    return datos


def escala_precipitacion(valores):
    valores = np.asarray(valores, dtype=float)
    return np.where(valores <= 100, valores / 2, 50 + (valores - 100) / 20)


def preparar_curvas(datos):
    meses = datos["Numero_mes"].to_numpy(dtype=float)
    t = datos["Temperatura_C"].to_numpy(dtype=float)
    p = datos["Precipitacion_mm"].to_numpy(dtype=float)
    # Incluir los cruces exactos de las curvas y el cambio de escala en 100 mm.
    posiciones = list(np.linspace(0.5, 12.5, 481)) + list(meses)
    for diferencias in (p - 2*t, p - 100, t):
        for i in range(11):
            a, b = diferencias[i:i+2]
            if a*b < 0:
                posiciones.append(float(meses[i] - a / (b-a)))
    posiciones = np.unique(posiciones)
    temp = np.interp(posiciones, meses, t)
    lluvia = np.interp(posiciones, meses, p)
    return pd.DataFrame({
        "Posicion": posiciones, "T": temp, "P": lluvia,
        "P_grafica": escala_precipitacion(lluvia),
    })


def crear_grafico(datos, titulo):
    curvas = preparar_curvas(datos)
    puntos = datos.copy()
    puntos["P_grafica"] = escala_precipitacion(puntos["Precipitacion_mm"])
    minimo = min(0.0, math.floor(float(datos["Temperatura_C"].min()) / 5) * 5 - 2)
    altura_datos = max(float(curvas["T"].max()), float(curvas["P_grafica"].max()))
    maximo = max(15.0, math.ceil(altura_datos / 5) * 5 + 2)
    dominio = [minimo, maximo]
    eje_x = alt.X(
        "Posicion:Q", scale=alt.Scale(domain=[0.5, 12.5], nice=False),
        axis=alt.Axis(title=None, values=list(range(1, 13)), grid=False,
                      labelExpr=f"{MESES!r}[datum.value-1]", labelAngle=0),
    )

    def area(mascara, inferior, superior, color, opacidad):
        bloque = curvas[["Posicion"]].copy()
        bloque["Inferior"], bloque["Superior"] = inferior, superior
        mascara = np.asarray(mascara, dtype=bool)
        bloque["Tramo"] = np.cumsum(mascara != np.r_[False, mascara[:-1]])
        bloque = bloque.loc[mascara]
        return alt.Chart(bloque).mark_area(color=color, opacity=opacidad).encode(
            x=eje_x,
            y=alt.Y("Inferior:Q", scale=alt.Scale(domain=dominio, nice=False), axis=None),
            y2="Superior:Q", detail="Tramo:N",
        )

    temperatura = curvas["T"].to_numpy()
    lluvia = curvas["P_grafica"].to_numpy()
    lluvia_baja = np.minimum(lluvia, 50)
    suelo_humedo = np.maximum(temperatura, 0)
    capas = [
        area(curvas["P"] <= 2*temperatura, lluvia, temperatura, "#e7ae36", 0.5),
        area(lluvia_baja >= suelo_humedo, suelo_humedo, lluvia_baja, "#72b9e8", 0.45),
        area(curvas["P"] >= 100, np.full(len(curvas), 50), lluvia, "#1468a0", 0.85),
    ]
    capas.extend(crear_tramas(curvas, dominio, eje_x))

    marcas_t = list(range(int(math.ceil(minimo / 10) * 10), int(min(50, maximo)) + 1, 10))
    marcas_p = list(range(0, int(min(50, maximo)) + 1, 10))
    if maximo > 50:
        marcas_p += list(range(50, int(maximo) + 1, 5))
    marcas_p = sorted(set(marcas_p))
    capas.append(alt.Chart(curvas).mark_line(color="#c83232", strokeWidth=2.5).encode(
        x=eje_x, y=alt.Y("T:Q", scale=alt.Scale(domain=dominio, nice=False),
                        axis=alt.Axis(title="Temperatura (°C)", orient="left",
                                      values=marcas_t, titleColor="#c83232", labelColor="#c83232", grid=False)),
    ))
    capas.append(alt.Chart(curvas).mark_line(color="#1468a0", strokeWidth=2.5).encode(
        x=eje_x, y=alt.Y("P_grafica:Q", scale=alt.Scale(domain=dominio, nice=False),
                        axis=alt.Axis(title="Precipitación (mm)", orient="right", values=marcas_p,
                                      labelExpr="datum.value <= 50 ? datum.value*2 : 100+(datum.value-50)*20",
                                      titleColor="#1468a0", labelColor="#1468a0", grid=False)),
    ))
    tooltip = [alt.Tooltip("Mes:N", title="Mes"),
               alt.Tooltip("Temperatura_C:Q", title="T (°C)", format=".1f"),
               alt.Tooltip("Precipitacion_mm:Q", title="P (mm)", format=".1f"),
               alt.Tooltip("Condicion:N", title="Condición")]
    for campo, color in (("Temperatura_C", "#c83232"), ("P_grafica", "#1468a0")):
        capas.append(alt.Chart(puntos).mark_point(color=color, filled=True, size=50).encode(
                        x=alt.X(
                "Numero_mes:Q",
                scale=alt.Scale(domain=[0.5, 12.5], nice=False),
                axis=alt.Axis(
                    title=None,
                    values=list(range(1, 13)),
                    labelExpr=f"{MESES!r}[datum.value-1]",
                    labelAngle=0,
                    grid=False,
                    domain=True,
                ),
            ),
            y=alt.Y(f"{campo}:Q", scale=alt.Scale(domain=dominio, nice=False), axis=None),
            tooltip=tooltip,
        ))
    if maximo > 50:
        capas.append(alt.Chart(pd.DataFrame({"Umbral": [50]})).mark_rule(
            color="#1468a0", strokeDash=[4, 4], opacity=0.6
        ).encode(y=alt.Y("Umbral:Q", scale=alt.Scale(domain=dominio, nice=False), axis=None)))
    return alt.layer(*capas).resolve_scale(y="independent").properties(
        title=titulo, width=650, height=450
    ).configure_view(stroke=None).configure_axis(
    labelFontSize=12,
    titleFontSize=13,
    domain=True,
    domainColor="black",
    domainWidth=1.2,
    )


def periodos_disponibles(registros):
    """Períodos únicos en orden de aparición: el primero es el inicial."""
    columna = next((c for c in registros.columns
                    if nombre_normalizado(c) == "periodo"), None)
    if columna is None:
        raise ValueError("Los registros no contienen una columna Periodo / Período.")
    valores = registros[columna].astype("string").str.strip().replace("", pd.NA)
    return valores.dropna().drop_duplicates().tolist()


def mostrar_climodiagrama(
    base,
    x_punto,
    y_punto,
    nombre_archivo=None,
    registros_tf=None,
    registros_clima=None,
    contenedor_periodo=None,
    datos_punto=None,
):
    """Grafica el período elegido de los registros del punto seleccionado.

    registros_tf permite usar el orden y todos los períodos de TF. Si no se
    proporciona, se usa el orden de los registros del archivo mensual.
    """
    try:
        ruta = localizar_csv(base, nombre_archivo)
        if registros_clima is None:
            tabla = cargar_clima(str(ruta), ruta.stat().st_mtime_ns)
            registros = filas_del_punto(tabla, x_punto, y_punto)
        else:
            registros = normalizar_clima(registros_clima)
        fuente_periodos = registros_tf if registros_tf is not None else registros
        periodos = periodos_disponibles(fuente_periodos)
        if not periodos:
            st.info("No hay períodos disponibles para este punto de Julián.")
            return None
        # La clave cambia con el punto, archivo o lista de períodos; comienza
        # en el primer registro y conserva la elección en las demás ejecuciones.
        identidad = repr((str(ruta.resolve()), ruta.stat().st_mtime_ns,
                          float(x_punto), float(y_punto), periodos))
        clave = "clima_" + hashlib.sha256(identidad.encode("utf-8")).hexdigest()[:20]
        selector = contenedor_periodo.selectbox if contenedor_periodo is not None else st.selectbox
        periodo = selector(
            "Período del climodiagrama", periodos, index=0, key=clave + "_periodo"
        )
        elegidos = registros.loc[registros["Período"] == periodo]
        if elegidos.empty:
            st.info(f"No hay datos mensuales para el período {periodo} en las coordenadas "
                    "exactas de este punto de Julián.")
            return None
        if len(elegidos) > 1:
            codigos = elegidos["Código"].fillna("Sin código").tolist() if "Código" in elegidos else list(range(1, len(elegidos)+1))
            nombres = elegidos["Nombre"].tolist()
            indice = st.selectbox(
                "Registro para este período", list(range(len(elegidos))), index=0,
                format_func=lambda i: f"{i+1}. {nombres[i]} · {codigos[i]}",
                key=clave + "_registro_" + str(periodos.index(periodo)),
            )
            fila = elegidos.iloc[indice]
        else:
            fila = elegidos.iloc[0]

        mensuales = datos_mensuales(fila)
        punto = datos_punto if datos_punto is not None else {}

        def texto_dato(valor):
            if pd.isna(valor) or not str(valor).strip():
                return "No disponible"
            return str(valor).strip()

        estacion = texto_dato(punto.get("Nombre", fila["Nombre"]))
        provincia = texto_dato(punto.get("Provincia"))
        municipio = texto_dato(punto.get("Municipio"))

        altitud = punto.get(
            "Altitud",
            punto.get("Altitud_MDT200", fila.get("Altitud")),
        )

        altitud_texto = (
            f"{float(altitud):.0f} m"
            if pd.notna(altitud)
            else "No disponible"
        )

        encabezado = alt.TitleParams(
            text="Climodiagrama",
            subtitle=[
                f"Cuadrícula Phytoclima {estacion}",
                (
                    f"Coordenadas (EPSG:25830): "
                    f"X = {float(x_punto):.0f} m · "
                    f"Y = {float(y_punto):.0f} m"
                ),
                f"Altitud: {altitud_texto}",
                f"Provincia: {provincia}",
                f"Municipio: {municipio}",
                f"Periodo: {periodo}",
            ],
            anchor="start",
            fontSize=18,
            subtitleFontSize=12,
            subtitleLineHeight=18,
            offset=14,
        )

        grafico = crear_grafico(mensuales, encabezado)
  

#        st.altair_chart(grafico, use_container_width=True)

        with st.container(
            horizontal=True,
            horizontal_alignment="center",
        ):
        
            st.altair_chart(grafico, width="content")

        especificacion = grafico.properties(
            width=650,
            height=450,
            background="white",
        ).to_json()

        st.download_button(
            label="Descargar climodiagrama JPG",
            data=crear_jpg(especificacion),
            file_name=f"climodiagrama_{estacion}_{periodo}.jpg",
            mime="image/jpeg",
            on_click="ignore",
            key=clave + "_jpg",
        )

        st.caption(
            "Rojo: temperatura · Azul: precipitación · "
            "Ocre punteado: seco (P < 2T) · "
            "Azul con rayado vertical: húmedo · "
            "Azul oscuro: precipitación superior a 100 mm. "
            "Escala 1 °C : 2 mm hasta 100 mm; "
            "por encima, 1 unidad vertical : 20 mm."
        )
        #if (str(periodo).isdigit() and len(str(periodo)) == 4) or re.fullmatch(r"(\d{4})-\1", str(periodo)):
        #    st.caption("El gráfico corresponde a un año individual, no a una normal climatológica de varios años.")
        with st.expander("Ver los datos mensuales del climodiagrama"):
            st.dataframe(mensuales, use_container_width=True, hide_index=True)
        return mensuales
    except Exception as error:
        st.error(f"No se ha podido preparar el climodiagrama: {error}")
        return None
