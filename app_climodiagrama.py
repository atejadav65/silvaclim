from pathlib import Path
import json
from urllib.request import Request, urlopen
import folium
import numpy as np
import pandas as pd
import streamlit as st
from pyproj import Transformer
from shapely.geometry import Point, box, mapping, shape
from shapely.ops import unary_union
from streamlit_folium import st_folium
from climodiagrama import mostrar_climodiagrama, es_archivo_clima
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED

st.set_page_config(page_title="Consulta Resultados Diagnosis Fitoclimáticas", layout="wide")
st.title("Consulta de los Resultados de Diagnosis fitoclimáticas por selección geográfica")

BASE = Path(__file__).resolve().parent
CARPETA_DATOS = BASE / "datos"
ARCHIVO_LIMITE = BASE / "limites" / "zona_estudio.geojson"
FUENTE = (
    "https://raw.githubusercontent.com/datasets/geo-countries/"
    "main/data/countries.geojson"
)
ruta_pdf = BASE / "documentacion" / "documentacion.pdf"

st.sidebar.subheader("Documentación")

if ruta_pdf.is_file():
    st.sidebar.download_button(
        label="Descargar documentación (PDF)",
        data=ruta_pdf.read_bytes(),
        file_name="documentacion.pdf",
        mime="application/pdf",
        on_click="ignore",
    )
else:
    st.sidebar.caption("Documentación todavía no disponible.")

@st.cache_resource(max_entries=1)
def cargar_limite(ruta_texto):
    ruta = Path(ruta_texto)
    if ruta.is_file():
        geometria = shape(json.loads(ruta.read_text(encoding="utf-8")))
    else:
        # Descargar los países una sola vez y guardar únicamente nuestra zona.
        peticion = Request(FUENTE, headers={"User-Agent": "ConsultaGeografica/1.0"})
        with urlopen(peticion, timeout=60) as respuesta:
            paises = json.load(respuesta)

        regiones = {}
        for elemento in paises["features"]:
            codigo = elemento["properties"].get("ISO3166-1-Alpha-3")
            if codigo in {"ESP", "PRT", "AND", "GIB"}:
                regiones[codigo] = shape(elemento["geometry"])

        faltan = {"ESP", "PRT", "AND", "GIB"} - regiones.keys()
        if faltan:
            raise ValueError(f"Faltan límites en la fuente: {', '.join(sorted(faltan))}")

        def componentes(geometria):
            if geometria.geom_type == "Polygon":
                return [geometria]
            return list(geometria.geoms)

        espana = componentes(regiones["ESP"])
        portugal = componentes(regiones["PRT"])

        # La pieza más extensa de cada país es su territorio peninsular.
        partes = [max(espana, key=lambda p: p.area),
                  max(portugal, key=lambda p: p.area),
                  regiones["AND"], regiones["GIB"]]

        # Esta ventana identifica las piezas de Baleares del mapa de España.
        # El límite admitido conserva sus costas, no el rectángulo completo.
        ventana_baleares = box(0, 38, 5, 41)
        baleares = [p for p in espana
                    if ventana_baleares.covers(p.representative_point())]
        if not baleares:
            raise ValueError("No se han encontrado las islas Baleares en la fuente.")
        partes.extend(baleares)
        geometria = unary_union(partes)
        if not geometria.is_valid:
            geometria = geometria.buffer(0)
        if geometria.is_empty or not geometria.is_valid:
            raise ValueError("El límite geográfico no es válido.")

        ruta.parent.mkdir(parents=True, exist_ok=True)
        temporal = ruta.with_suffix(".tmp")
        temporal.write_text(json.dumps(mapping(geometria)), encoding="utf-8")
        temporal.replace(ruta)

    if geometria.is_empty or not geometria.is_valid:
        raise ValueError("El archivo de límites no contiene una geometría válida.")
    return geometria


@st.cache_resource(max_entries=1)
def cargar_tabla(ruta, modificacion):
    # Recurso compartido de solo lectura: no modificar después de cargarlo.

    try:
        tabla = pd.read_csv(ruta, sep=";", encoding="utf-8-sig")
    except UnicodeDecodeError:
        tabla = pd.read_csv(ruta, sep=";", encoding="cp1252")
    tabla.columns = tabla.columns.str.strip()
    if not {"X", "Y"}.issubset(tabla.columns):
        raise ValueError("La tabla debe contener las columnas X e Y.")
    for columna in ["X", "Y"]:
        tabla[columna] = pd.to_numeric(tabla[columna], errors="coerce")
    validas = np.isfinite(tabla["X"]) & np.isfinite(tabla["Y"])
    tabla = tabla.loc[validas].reset_index(drop=True)
    puntos = tabla[["X", "Y"]].drop_duplicates().reset_index(drop=True)
    if puntos.empty:
        raise ValueError("La tabla no contiene coordenadas válidas.")
    return tabla, puntos

@st.cache_data(max_entries=64, show_spinner=False)
def consultar_otro_csv(ruta_texto, modificacion, x_punto, y_punto):
    for codificacion in ["utf-8-sig", "cp1252"]:
        encontrados = []

        try:
            # Leer por bloques para admitir también tablas grandes.
            with pd.read_csv(
                ruta_texto,
                sep=";",
                encoding=codificacion,
                chunksize=100000,
                low_memory=False,
            ) as lector:
                for bloque in lector:
                    bloque.columns = bloque.columns.str.strip()

                    if not {"X", "Y"}.issubset(bloque.columns):
                        raise ValueError("Faltan las columnas X e Y.")

                    x_bloque = pd.to_numeric(
                        bloque["X"], errors="coerce"
                    )
                    y_bloque = pd.to_numeric(
                        bloque["Y"], errors="coerce"
                    )

                    coincidencias = bloque.loc[
                        (x_bloque == x_punto)
                        & (y_bloque == y_punto)
                    ]

                    if not coincidencias.empty:
                        encontrados.append(coincidencias)

            if encontrados:
                return pd.concat(encontrados, ignore_index=True)

            return pd.DataFrame()

        except UnicodeDecodeError:
            continue

    raise ValueError("No se ha podido interpretar la codificación.")

try:
    with st.spinner("Preparando el límite geográfico…"):
        limite = cargar_limite(str(ARCHIVO_LIMITE))
except Exception as error:
    st.error(f"No se ha podido preparar la zona de estudio: {error}")
    st.info("La primera ejecución necesita Internet para descargar los límites.")
    st.stop()

if not CARPETA_DATOS.is_dir():
    st.info("Crea la carpeta 'datos' junto a app.py y añade tus CSV.")
    st.stop()
archivos = sorted(p for p in CARPETA_DATOS.iterdir()
                  if p.is_file() and p.suffix.lower() == ".csv")
if not archivos:
    st.info("No hay archivos CSV en la carpeta 'datos'.")
    st.stop()

ruta = next((p for p in archivos if p.name.casefold() == "datos_fitoclimaticos.csv"), 
            CARPETA_DATOS / "datos_fitoclimaticos.csv")
nombre = ruta.name

if not ruta.is_file():
    st.error(f"No se encuentra datos/{nombre}")
    st.stop()

version = ruta.stat().st_mtime_ns

st.sidebar.write(f"Tabla de referencia: {nombre}")

try:
    with st.spinner("Leyendo la tabla del servidor…"):
        tabla, puntos = cargar_tabla(str(ruta), version)
except Exception as error:
    st.error(f"No se ha podido cargar la tabla: {error}")
    st.stop()

st.sidebar.write(f"Filas con coordenadas válidas: {len(tabla):,}")
st.sidebar.write(f"Puntos distintos: {len(puntos):,}")
st.sidebar.caption("Sistema de coordenadas supuesto: EPSG:25830.")
st.sidebar.caption("Zona admitida: península ibérica y Baleares.")
st.sidebar.caption("Límites cartográficos aproximados: Natural Earth / geo-countries.")

mapa = folium.Map(location=[40.1, -3.0], zoom_start=6, tiles="OpenStreetMap")
folium.GeoJson(
    mapping(limite),
    name="Zona de estudio",
    style_function=lambda _: {
        "color": "#16803c", "weight": 2,
        "fillColor": "#22c55e", "fillOpacity": 0.08,
    },
    # Dejar que los clics lleguen al mapa, también dentro del polígono.
    interactive=False,
).add_to(mapa)

# folium.LatLngPopup().add_to(mapa) muestralat y longitud

clave_mapa = f"mapa_{nombre}_{version}"

estado_mapa = st.session_state.get(clave_mapa) or {}
ultimo_clic = estado_mapa.get("last_clicked")

marcadores = folium.FeatureGroup(name="Punto seleccionado")

if ultimo_clic:
    convertir = Transformer.from_crs(
        "EPSG:4326", "EPSG:25830", always_xy=True
    )

    x_mapa, y_mapa = convertir.transform(
        ultimo_clic["lng"],
        ultimo_clic["lat"],
    )

    folium.Marker(
        location=[ultimo_clic["lat"], ultimo_clic["lng"]],
        popup=folium.Popup(
            f"<b>Coordenadas EPSG:25830</b><br>"
            f"X: {x_mapa:.2f} m<br>"
            f"Y: {y_mapa:.2f} m",
            max_width=250,
            show=True,
        ),
        tooltip="Coordenadas del punto seleccionado",
    ).add_to(marcadores)

ruta_tf = ruta

if ruta_tf.is_file():
    tabla_tf, puntos_tf = cargar_tabla(
        str(ruta_tf),
        ruta_tf.stat().st_mtime_ns,
    )

    xmin = float(puntos_tf["X"].min())
    xmax = float(puntos_tf["X"].max())
    ymin = float(puntos_tf["Y"].min())
    ymax = float(puntos_tf["Y"].max())

    convertir_limites = Transformer.from_crs(
        "EPSG:25830", "EPSG:4326", always_xy=True
    )

    esquinas_mapa = []

    for x_esquina, y_esquina in [
        (xmin, ymin),
        (xmax, ymin),
        (xmax, ymax),
        (xmin, ymax),
    ]:
        longitud, latitud = convertir_limites.transform(
            x_esquina, y_esquina
        )
        esquinas_mapa.append([latitud, longitud])

    folium.Polygon(
        locations=esquinas_mapa,
        color="orange",
        weight=3,
        fill=True,
        fill_opacity=0.05,
        interactive=False,
    ).add_to(mapa)

else:
    st.warning("No se encuentra datos/datos_fitoclimaticos.csv")


seleccion = st_folium(
    mapa,
    height=450,
    use_container_width=True,
    returned_objects=["last_clicked"],
    feature_group_to_add=marcadores,
    key=clave_mapa,
)

clic = seleccion.get("last_clicked") if seleccion else None
if not clic:
    st.stop()

# Validar antes de transformar coordenadas o buscar en las tablas.
if not limite.covers(Point(clic["lng"], clic["lat"])):
    st.warning("Fuera de la zona de estudio. Selecciona un punto en la península ibérica o en Baleares.")
    st.stop()

a_utm = Transformer.from_crs("EPSG:4326", "EPSG:25830", always_xy=True)
x, y = a_utm.transform(clic["lng"], clic["lat"])
distancia2 = (puntos["X"] - x) ** 2 + (puntos["Y"] - y) ** 2
indice = distancia2.idxmin()
cercano = puntos.loc[indice]
distancia = float(distancia2.loc[indice]) ** 0.5

if distancia >= 500:
    st.warning(
        f"No hay datos a menos de 500 metros del punto seleccionado. "
        f"El punto más cercano está a {distancia:,.1f} metros. "
        "Selecciona otra ubicación."
    )
    st.stop()

st.info(
    f"El punto más cercano de la tabla está a "
    f"{distancia:,.1f} metros del punto seleccionado."
)

st.subheader("Resultado")
st.write(f"Punto seleccionado: X = {x:.2f}, Y = {y:.2f}")
st.write(f"Punto del CSV más cercano: X = {cercano['X']:.2f}, Y = {cercano['Y']:.2f}")
# st.write(f"Distancia aproximada: {distancia:,.1f} metros")
resultados = tabla.loc[(tabla["X"] == cercano["X"]) & (tabla["Y"] == cercano["Y"])]
st.dataframe(resultados, use_container_width=True, hide_index=True)

datos_climodiagrama = mostrar_climodiagrama(
    BASE, float(cercano["X"]), float(cercano["Y"])
)

st.subheader("Resultados de las Diagnosis Fitoclimática")

tablas_descarga = {
    f"resultados_{Path(nombre).stem}.csv": resultados
}

if datos_climodiagrama is not None:
    tablas_descarga["climodiagrama_mensual.csv"] = datos_climodiagrama

for otra_ruta in archivos:
    if otra_ruta == ruta or es_archivo_clima(otra_ruta.name):
        continue

    with st.expander(otra_ruta.name, expanded=True):
        try:
            with st.spinner("Buscando datos del mismo punto…"):
                otros_resultados = consultar_otro_csv(
                    str(otra_ruta),
                    otra_ruta.stat().st_mtime_ns,
                    float(cercano["X"]),
                    float(cercano["Y"]),
                )

            if otros_resultados.empty:
                st.info("Esta tabla no tiene registros para ese punto.")
            else:
                st.dataframe(
                    otros_resultados,
                    use_container_width=True,
                    hide_index=True,
                )
                tablas_descarga[
                    f"resultados_{otra_ruta.stem}.csv"
                ] = otros_resultados

        except Exception as error:
            st.error(f"No se ha podido consultar esta tabla: {error}")
archivo_zip = BytesIO()

with ZipFile(archivo_zip, "w", compression=ZIP_DEFLATED) as zip_resultados:
    for nombre_csv, tabla_resultado in tablas_descarga.items():
        contenido = tabla_resultado.to_csv(
            index=False,
            sep=";",
        ).encode("utf-8-sig")

        zip_resultados.writestr(nombre_csv, contenido)

st.download_button(
    label="Descargar todos los resultados",
    data=archivo_zip.getvalue(),
    file_name=(
        f"resultados_X{cercano['X']:.0f}"
        f"_Y{cercano['Y']:.0f}.zip"
    ),
    mime="application/zip",
    on_click="ignore",
    key="descargar_todos",
)