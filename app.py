"""Consulta fitoclimática desde los puntos de la malla."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED

import folium
import numpy as np
import pandas as pd
import streamlit as st
from html import escape

from pyproj import Transformer
from streamlit_folium import st_folium

from climodiagrama import FUENTE_JULIAN, mostrar_climodiagrama
from consulta_datos import consultar_coordenada, consultar_nombre, leer_tabla
from puntos_rapidos import dibujar_puntos_rapidos, limites_de_vista
from indice_clima import preparar_indice_nombre


BASE = Path(__file__).resolve().parent
CARPETA_DATOS = BASE / "datos"
CARPETA_DIAGNOSIS = CARPETA_DATOS / "diagnosis"
FUENTE_CLIMA = "DatosTermoPluvimetricos.csv"
RADIO_SELECCION = 1000.0


def buscar_archivo(archivos, nombre):
    return next((p for p in archivos if p.name.casefold() == nombre.casefold()), None)


@st.cache_resource(max_entries=2, show_spinner=False)
def cargar_puntos_julian(ruta_texto, modificacion):
    """Carga la malla una vez; no modificar los resultados compartidos."""
    tabla = leer_tabla(ruta_texto)
    tabla.columns = tabla.columns.str.strip()
    tabla = tabla.rename(columns={
        "X_ETRS89": "X", "Y_ETRS89": "Y", "Altitud_MDT200": "Altitud",
    })
    if not {"X", "Y"}.issubset(tabla.columns):
        raise ValueError("La malla no contiene X_ETRS89 e Y_ETRS89.")
    for columna in ("X", "Y", "Altitud"):
        if columna in tabla:
            tabla[columna] = pd.to_numeric(
                tabla[columna].astype("string").str.replace(",", ".", regex=False),
                errors="coerce",
            )
    validas = np.isfinite(tabla["X"]) & np.isfinite(tabla["Y"])
    tabla = tabla.loc[validas].reset_index(drop=True)
    puntos = tabla[["X", "Y"]].drop_duplicates().reset_index(drop=True)
    if puntos.empty:
        raise ValueError("La malla no contiene coordenadas válidas.")
    return tabla, puntos


def seleccionar_punto(puntos, longitud, latitud):
    convertir = Transformer.from_crs("EPSG:4326", "EPSG:25830", always_xy=True)
    x, y = convertir.transform(longitud, latitud)
    if not np.isfinite([x, y]).all():
        raise ValueError("El clic no contiene coordenadas válidas.")
    distancias = (puntos["X"] - x) ** 2 + (puntos["Y"] - y) ** 2
    indice = distancias.idxmin()
    return puntos.loc[indice], float(distancias.loc[indice]) ** 0.5, x, y


st.set_page_config(page_title="SILVACLIM", layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stMainBlockContainer"] {
        padding-top: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("SILVACLIM")
st.caption("Diagnosis fitoclimática de la España peninsular y balear")  
st.caption("Selecciona un punto del mapa para consultar y descargar en medias de 20 años sus datos termopluviométricos, "
            "factores fitoclimáticos, climodiagramas y diagnosis fitoclimáticas.")

with st.sidebar:
    st.title("SILVACLIM Consulta Diagnosis fitoclimáticas")
    col_izq, col_logo, col_der = st.columns([1, 2, 1])

    with col_logo:
        st.image(BASE / "static" / "logo_silvaclim.png", width=80)

    st.divider()

st.sidebar.subheader("Documentación")

ruta_pdf = BASE / "documentacion" / "documentacion.pdf"
if ruta_pdf.is_file():
    st.sidebar.download_button(
        "Descargar documentación (PDF)", ruta_pdf.read_bytes(),
        file_name="documentacion.pdf", mime="application/pdf", on_click="ignore",
    )
else:
    st.sidebar.caption("Documentación todavía no disponible.")

if not CARPETA_DATOS.is_dir():
    st.error("No se encuentra la carpeta datos junto a app_rocio.py.")
    st.stop()
archivos = sorted(p for p in CARPETA_DATOS.iterdir()
                  if p.is_file() and p.suffix.lower() == ".csv")
ruta_julian = buscar_archivo(archivos, FUENTE_JULIAN)

if ruta_julian is None:
    st.error(f"No se encuentra datos/{FUENTE_JULIAN}")
    st.stop()
version_julian = ruta_julian.stat().st_mtime_ns

try:
    with st.spinner("Preparando los puntos de la malla…"):
        tabla_julian, puntos = cargar_puntos_julian(str(ruta_julian), version_julian)
except Exception as error:
    st.error(f"No se ha podido cargar la malla: {error}")
    st.stop()

st.sidebar.write(f"Tabla de puntos: {ruta_julian.name}")
st.sidebar.write(f"Puntos distintos: {len(puntos):,}")
st.sidebar.caption("Sistema de coordenadas supuesto: EPSG:25830.")
st.sidebar.caption("Selecciona una ubicación a menos de 1.000 metros de un punto de malla.")

mapa = folium.Map(location=[40.1, -3.0], zoom_start=6, tiles=None)
folium.TileLayer(
    tiles=(
        "https://www.ign.es/wmts/mapa-raster"
        "?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0"
        "&LAYER=MTN&STYLE=default&TILEMATRIXSET=GoogleMapsCompatible"
        "&FORMAT=image/jpeg&TILEMATRIX={z}&TILECOL={x}&TILEROW={y}"
    ),
    attr="© Instituto Geográfico Nacional de España", name="Topográfico IGN",
    max_native_zoom=17, max_zoom=19,
).add_to(mapa)
clave_mapa = f"mapa_vista_{version_julian}"
estado_mapa = st.session_state.get(clave_mapa) or {}
ultimo_clic = estado_mapa.get("last_clicked")
marcadores = folium.FeatureGroup(name="Punto de malla seleccionado")

if ultimo_clic:
    punto_anterior, distancia_anterior, x_mapa, y_mapa = seleccionar_punto(
        puntos, ultimo_clic["lng"], ultimo_clic["lat"]
    )

    if distancia_anterior < RADIO_SELECCION:
        # Recuperar la fila completa de la malla.
        fila_punto = tabla_julian.loc[
            (tabla_julian["X"] == punto_anterior["X"])
            & (tabla_julian["Y"] == punto_anterior["Y"])
        ].iloc[0]

        provincia = escape(str(fila_punto["Provincia"]))
        localidad = escape(str(fila_punto["Municipio"]))

        folium.Marker(
            location=[ultimo_clic["lat"], ultimo_clic["lng"]],
            popup=folium.Popup(
                f"<b>Coordenadas EPSG:25830</b><br>"
                f"X: {x_mapa:.2f} m<br>"
                f"Y: {y_mapa:.2f} m<br><br>"
                f"<b>Provincia:</b> {provincia}<br>"
                f"<b>Localidad:</b> {localidad}",
                max_width=300,
                show=True,
            ),
            tooltip="Coordenadas y localidad del punto seleccionado",
        ).add_to(marcadores)


limites_vista = limites_de_vista(estado_mapa.get("bounds"))

if limites_vista is None:
    limites_vista = (-16.0, 30.0, 14.0, 50.0)
zoom_vista = estado_mapa.get("zoom") or 6
puntos_mostrados = dibujar_puntos_rapidos(
    marcadores, puntos, version=f"{ruta_julian}:{version_julian}", color="orange", radio=2,
    limites=limites_vista, zoom=zoom_vista, max_puntos=20000,
)
mapa.get_root().header.add_child(
    folium.Element(
        """
        <style>
        .leaflet-container,
        .leaflet-grab,
        .leaflet-container .leaflet-interactive {
            cursor: default !important;
        }
        </style>
        """
    )
)
seleccion = st_folium(
    mapa, height=450, use_container_width=True, returned_objects=["last_clicked", "bounds", "zoom"],
    feature_group_to_add=marcadores, key=clave_mapa,
)
st.caption(
    f"Puntos representados en esta vista: {puntos_mostrados:,}. "
    "Acerca el mapa para ver más detalle. La selección utiliza siempre la malla completa."
)
clic = seleccion.get("last_clicked") if seleccion else None
if not clic:
    st.stop()
cercano, distancia, x_clic, y_clic = seleccionar_punto(puntos, clic["lng"], clic["lat"])
if distancia >= RADIO_SELECCION:
    st.warning(f"El punto de malla más cercano está a {distancia:,.1f} metros. "
               "Selecciona una ubicación a menos de 1.000 metros de la malla.")
    st.stop()
x_punto, y_punto = float(cercano["X"]), float(cercano["Y"])
st.write(f"Coordenadas del clic: X = {x_clic:.2f}, Y = {y_clic:.2f}")
st.write(f"Punto de malla seleccionado: X = {x_punto:.0f}, Y = {y_punto:.0f}")
st.caption(f"Distancia del clic al punto: {distancia:,.1f} metros.")

resultados_julian = tabla_julian.loc[
    (tabla_julian["X"] == x_punto) & (tabla_julian["Y"] == y_punto)
]
fila_punto = resultados_julian.iloc[0]

st.write(f"Provincia: {fila_punto['Provincia']}")
st.write(f"Localidad: {fila_punto['Municipio']}")

tablas_descarga = {f"resultados_{ruta_julian.stem}.csv": resultados_julian}

st.subheader("Datos termopluviométricos")
ruta_clima = buscar_archivo(archivos, FUENTE_CLIMA)
resultados_clima = pd.DataFrame()

if ruta_clima is None:
    st.info(f"Falta datos/{FUENTE_CLIMA}. Puedes consultar las diagnosis disponibles.")
else:
    try:
        if "Nombre" not in resultados_julian.columns:
            raise ValueError("La malla debe contener el campo Nombre para consultar los datos mensuales.")
        nombres_punto = resultados_julian["Nombre"].astype("string").str.strip().dropna()
        nombres_punto = nombres_punto.loc[nombres_punto.ne("")].unique()
        if len(nombres_punto) != 1:
            raise ValueError("Las coordenadas seleccionadas deben corresponder a un único Nombre en la malla.")
        nombre_punto = str(nombres_punto[0])
        st.caption(f"Nombre del punto seleccionado: {nombre_punto}")
        estado_clima = ruta_clima.stat()
        clave_temporal = (str(ruta_clima.resolve()), estado_clima.st_mtime_ns,
                          estado_clima.st_size, nombre_punto)
        if st.session_state.get("clima_temporal_clave") != clave_temporal:
            barra = st.progress(0.0, text="Comprobando el índice de datos mensuales…")
            try:
                preparar_indice_nombre(
                    str(ruta_clima),
                    progreso=lambda leidos, total, mensaje: barra.progress(
                        min(leidos / max(total, 1), 1.0), text=mensaje,
                    ),
                )
                with st.spinner("Cargando la tabla temporal del punto seleccionado…"):
                    temporal = consultar_nombre(
                        str(ruta_clima), estado_clima.st_mtime_ns, nombre_punto,
                    )
                st.session_state["clima_temporal"] = temporal
                st.session_state["clima_temporal_clave"] = clave_temporal
            finally:
                barra.empty()
        resultados_clima = st.session_state["clima_temporal"]
        if resultados_clima.empty:
            st.info("No hay registros termopluviométricos con el Nombre del punto seleccionado.")
        else:
            st.dataframe(resultados_clima, use_container_width=True, hide_index=True)
            tablas_descarga[f"resultados_{ruta_clima.stem}.csv"] = resultados_clima
    except Exception as error:
        st.error(f"No se ha podido consultar la tabla termopluviométrica: {error}")


st.subheader("Factores fitoclimáticos")

ruta_factores = (
    CARPETA_DATOS
    / "TF-Surfer_mm1_1951_2025_TablaBase_mm20.csv"
)

if not ruta_factores.is_file():
    st.info(f"No se encuentra la tabla: {ruta_factores.name}")

else:
    try:
        nombre_tf = str(fila_punto["Nombre"]).strip()
        estado_tf = ruta_factores.stat()

        clave_tf = (
            str(ruta_factores.resolve()),
            estado_tf.st_mtime_ns,
            estado_tf.st_size,
            nombre_tf,
        )

        # Cargar una sola vez los registros de este punto.
        if st.session_state.get("factores_temporal_clave") != clave_tf:
            barra_tf = st.progress(
                0.0,
                text="Comprobando el índice de factores fitoclimáticos…",
            )

            try:
                preparar_indice_nombre(
                    str(ruta_factores),
                    progreso=lambda leidos, total, mensaje:
                        barra_tf.progress(
                            min(leidos / max(total, 1), 1.0),
                            text=mensaje,
                        ),
                )

                registros_tf = consultar_nombre(
                    str(ruta_factores),
                    estado_tf.st_mtime_ns,
                    nombre_tf,
                )

                st.session_state["factores_temporal"] = registros_tf
                st.session_state["factores_temporal_clave"] = clave_tf

            finally:
                barra_tf.empty()

        resultados_factores = st.session_state["factores_temporal"]

        if resultados_factores.empty:
            st.info(
                "No hay factores fitoclimáticos para "
                f"el punto con Nombre {nombre_tf}."
            )

        else:
            st.dataframe(
                resultados_factores,
                use_container_width=True,
                hide_index=True,
            )

            # Incluir esta tabla en la descarga conjunta.
            tablas_descarga["factores_fitoclimaticos.csv"] = (
                resultados_factores
            )

    except Exception as error:
        st.error(
            f"No se han podido consultar los factores fitoclimáticos: {error}"
        )

st.subheader("Climodiagrama")
if resultados_clima.empty:
    st.info("El climodiagrama estará disponible cuando existan datos mensuales para este punto.")
else:
    datos_clima = mostrar_climodiagrama(
        BASE, x_punto, y_punto, nombre_archivo=ruta_clima.name,
        registros_clima=resultados_clima,datos_punto=fila_punto.to_dict(),
    )
    if datos_clima is not None:
        tablas_descarga["climodiagrama_mensual.csv"] = datos_clima

st.subheader("Diagnosis")
archivos_diagnosis = sorted(
    (p for p in CARPETA_DIAGNOSIS.iterdir()
     if p.is_file() and p.suffix.lower() == ".csv"),
    key=lambda p: p.name.casefold(),
) if CARPETA_DIAGNOSIS.is_dir() else []
if not archivos_diagnosis:
    st.info("Añade los CSV de diagnosis a datos/diagnosis para consultar sus resultados.")
for otra_ruta in archivos_diagnosis:
    with st.expander(otra_ruta.name, expanded=True):
        try:
            with st.spinner(f"Consultando {otra_ruta.name}…"):
                otros = consultar_coordenada(
                    str(otra_ruta), otra_ruta.stat().st_mtime_ns, x_punto, y_punto,
                )
            if otros.empty:
                st.info("Esta tabla no contiene registros para las coordenadas exactas seleccionadas.")
            else:
                st.dataframe(otros, use_container_width=True, hide_index=True)
                tablas_descarga[f"resultados_{otra_ruta.stem}.csv"] = otros
        except Exception as error:
            st.error(f"No se ha podido consultar esta tabla: {error}")

archivo_zip = BytesIO()
with ZipFile(archivo_zip, "w", compression=ZIP_DEFLATED) as zip_resultados:
    for nombre_csv, tabla_resultado in tablas_descarga.items():
        zip_resultados.writestr(
            nombre_csv, tabla_resultado.to_csv(index=False, sep=";").encode("utf-8-sig")
        )
            # Añadir los archivos de detalle de la estación seleccionada.
    carpeta_detalle = BASE / "datos" / "detalle"
    if carpeta_detalle.is_dir():
        nombres = resultados_julian["Nombre"].dropna().unique()

        if len(nombres) == 1:
            valor = nombres[0]

            if isinstance(valor, (float, np.floating)) and float(valor).is_integer():
                nombre_estacion = str(int(valor))
            else:
                nombre_estacion = str(valor).strip()

            for archivo_detalle in carpeta_detalle.iterdir():
                if (
                    archivo_detalle.is_file()
                    and archivo_detalle.stem.casefold()
                    == nombre_estacion.casefold()
                ):
                    zip_resultados.write(
                        archivo_detalle,
                        arcname=f"detalle/{archivo_detalle.name}",
                    )
        else:
            st.warning("No se puede identificar un único Nombre para añadir el detalle.")
    else:
        st.warning("No se encuentra la carpeta detalle.")

st.download_button(
    "Descargar todos los resultados", archivo_zip.getvalue(),
    file_name=f"resultados_X{x_punto:.0f}_Y{y_punto:.0f}.zip",
    mime="application/zip", on_click="ignore", key="descargar_todos",
)
