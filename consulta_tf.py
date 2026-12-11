"""Buscar un punto TF sin cargar el CSV completo en memoria."""
import numpy as np
import pandas as pd
import streamlit as st
from climodiagrama import detectar_codificacion


@st.cache_data(max_entries=32, show_spinner=False)
def consultar_tf_cercano(ruta, modificacion, x, y, radio=1000.0):
    mejor = None
    mejor_distancia2 = float(radio) ** 2
    resultados = []
    with pd.read_csv(ruta, sep=";", encoding=detectar_codificacion(ruta),
                     chunksize=100000, low_memory=False) as lector:
        for bloque in lector:
            bloque.columns = bloque.columns.str.strip()
            if not {"X", "Y"}.issubset(bloque.columns):
                raise ValueError("La tabla TF no contiene las columnas X e Y.")
            xx = pd.to_numeric(bloque["X"], errors="coerce")
            yy = pd.to_numeric(bloque["Y"], errors="coerce")
            validas = np.isfinite(xx) & np.isfinite(yy)
            cerca = validas & (xx-x).abs().lt(radio) & (yy-y).abs().lt(radio)
            if cerca.any():
                d2 = ((xx.loc[cerca]-x)**2 + (yy.loc[cerca]-y)**2)
                indice = d2.idxmin()
                distancia2 = float(d2.loc[indice])
                if distancia2 < mejor_distancia2:
                    mejor = (float(xx.loc[indice]), float(yy.loc[indice]))
                    mejor_distancia2 = distancia2
                    resultados = []
            if mejor is not None:
                coincidencias = bloque.loc[(xx == mejor[0]) & (yy == mejor[1])]
                if not coincidencias.empty:
                    resultados.append(coincidencias.copy())
    if mejor is None:
        return None, pd.DataFrame()
    punto = {"X": mejor[0], "Y": mejor[1], "distancia": mejor_distancia2**0.5}
    return punto, pd.concat(resultados, ignore_index=True)


# Consultas exactas de TF para las coordenadas elegidas en la malla de Julián.
# El índice guarda posiciones del CSV, no una copia de sus datos climáticos.
import csv
import codecs
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import uuid


def _firma_tf(ruta):
    estado = ruta.stat()
    return {"version": 1, "tamano": estado.st_size,
            "modificacion_ns": estado.st_mtime_ns}


def _numero_tf(valor):
    try:
        numero = float(valor.strip().replace(",", "."))
        return numero if math.isfinite(numero) else None
    except (ValueError, AttributeError):
        return None


def _codificacion_tf(ruta):
    # Una cabecera sin tildes no permite distinguir UTF-8 de CP1252.
    with ruta.open("rb") as entrada:
        muestra = entrada.read(1024 * 1024)
    for codificacion in ("utf-8-sig", "cp1252", "cp850"):
        try:
            codecs.getincrementaldecoder(codificacion)().decode(muestra, final=False)
            return codificacion
        except UnicodeDecodeError:
            continue
    raise ValueError("No se reconoce la codificación de la tabla TF.")


def _indice_tf_vigente(indice, firma):
    if not indice.is_file():
        return False
    try:
        conexion = sqlite3.connect(indice.as_uri() + "?mode=ro", uri=True)
        try:
            fila = conexion.execute("SELECT valor FROM metadatos WHERE clave='firma'").fetchone()
            return fila is not None and json.loads(fila[0]) == firma
        finally:
            conexion.close()
    except (sqlite3.Error, ValueError):
        return False


class _LineasTF:
    """Mantiene posiciones de bytes incluso con campos CSV entrecomillados."""

    def __init__(self, entrada, codificacion):
        self.entrada = entrada
        self.codificacion = codificacion

    def __iter__(self):
        return self

    def __next__(self):
        linea = self.entrada.readline()
        if not linea:
            raise StopIteration
        return linea.decode(self.codificacion)


def preparar_indice_tf(ruta_texto, progreso=None):
    """Prepara una vez el índice; progreso recibe bytes leídos y bytes totales.

    Recorre el CSV completo al crearlo o si cambia su tamaño o fecha. Agrupa
    registros consecutivos de un punto y admite puntos que reaparecen después.
    Conserva el orden original. Requiere escritura junto al CSV para el índice.
    """
    ruta = Path(ruta_texto).resolve()
    firma = _firma_tf(ruta)
    indice = ruta.with_name(ruta.name + ".indice.sqlite3")
    if _indice_tf_vigente(indice, firma):
        return indice
    codificacion = _codificacion_tf(ruta)
    temporal = indice.with_name(indice.name + "." + uuid.uuid4().hex + ".tmp")
    conexion = None
    try:
        conexion = sqlite3.connect(temporal)
        conexion.execute("PRAGMA journal_mode=OFF")
        conexion.execute("CREATE TABLE tramos (x REAL, y REAL, inicio INTEGER, fin INTEGER)")
        conexion.execute("CREATE TABLE metadatos (clave TEXT PRIMARY KEY, valor TEXT)")
        with ruta.open("rb") as entrada:
            lector = csv.reader(_LineasTF(entrada, codificacion), delimiter=";", strict=True)
            columnas = [c.strip() for c in next(lector)]
            if not {"X", "Y"}.issubset(columnas):
                raise ValueError("La tabla TF no contiene las columnas X e Y.")
            ix, iy = columnas.index("X"), columnas.index("Y")
            pendiente = None
            lote = []
            registros = 0
            while True:
                inicio = entrada.tell()
                try:
                    fila = next(lector)
                except StopIteration:
                    break
                fin = entrada.tell()
                if not fila:
                    continue
                if len(fila) != len(columnas):
                    raise ValueError(f"Registro CSV incorrecto en el byte {inicio}.")
                x, y = _numero_tf(fila[ix]), _numero_tf(fila[iy])
                if x is None or y is None:
                    if pendiente is not None:
                        lote.append(pendiente)
                        pendiente = None
                elif pendiente is not None and pendiente[:2] == (x, y):
                    pendiente = (x, y, pendiente[2], fin)
                else:
                    if pendiente is not None:
                        lote.append(pendiente)
                    pendiente = (x, y, inicio, fin)
                if len(lote) >= 10000:
                    conexion.executemany("INSERT INTO tramos VALUES (?, ?, ?, ?)", lote)
                    lote.clear()
                registros += 1
                if progreso is not None and registros % 100000 == 0:
                    progreso(fin, firma["tamano"])
            if pendiente is not None:
                lote.append(pendiente)
            conexion.executemany("INSERT INTO tramos VALUES (?, ?, ?, ?)", lote)
        if _firma_tf(ruta) != firma:
            raise ValueError("El CSV cambió durante la preparación. Vuelve a intentarlo.")
        conexion.execute("CREATE INDEX coordenadas ON tramos (x, y)")
        conexion.executemany("INSERT INTO metadatos VALUES (?, ?)", [
            ("firma", json.dumps(firma)), ("columnas", json.dumps(columnas)),
            ("codificacion", codificacion),
        ])
        conexion.commit()
        conexion.close()
        conexion = None
        os.replace(temporal, indice)
        if progreso is not None:
            progreso(firma["tamano"], firma["tamano"])
        return indice
    finally:
        if conexion is not None:
            conexion.close()
        if temporal.exists():
            temporal.unlink()


def consultar_tf_coordenada(ruta_texto, modificacion, x, y):
    """Devuelve TODOS los registros de X/Y exactas en su orden original.

    No selecciona otro punto cercano. El argumento modificacion mantiene la
    interfaz de la aplicación; la vigencia se comprueba contra el CSV real.
    Preparar el índice antes permite mostrar el progreso en la interfaz.
    """
    x, y = float(x), float(y)
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("Las coordenadas de consulta deben ser números finitos.")
    ruta = Path(ruta_texto).resolve()
    indice = preparar_indice_tf(ruta)
    conexion = sqlite3.connect(indice.as_uri() + "?mode=ro", uri=True)
    try:
        metadatos = dict(conexion.execute("SELECT clave, valor FROM metadatos"))
        tramos = conexion.execute(
            "SELECT inicio, fin FROM tramos WHERE x=? AND y=? ORDER BY inicio", (x, y)
        ).fetchall()
    finally:
        conexion.close()
    columnas = json.loads(metadatos["columnas"])
    if not tramos:
        return pd.DataFrame(columns=columnas)
    registros = []
    with ruta.open("rb") as entrada:
        for inicio, fin in tramos:
            entrada.seek(inicio)
            contenido = entrada.read(fin - inicio).decode(metadatos["codificacion"])
            registros.extend(fila for fila in csv.reader(
                io.StringIO(contenido), delimiter=";") if fila)
    tabla = pd.DataFrame(registros, columns=columnas)
    for columna in columnas:
        if columna in {"Codigo", "Código", "Nombre", "Periodo", "Período"}:
            continue
        valores = tabla[columna].str.strip().str.replace(",", ".", regex=False)
        tabla[columna] = pd.to_numeric(valores, errors="coerce")
    return tabla
