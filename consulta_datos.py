"""Lectura de CSV y consulta por coordenadas sin cargar tablas completas."""
from pathlib import Path
import csv
import warnings
import numpy as np
import pandas as pd
import streamlit as st
from climodiagrama import nombre_normalizado


def _formato(ruta, codificacion):
    with Path(ruta).open('r', encoding=codificacion, newline='') as archivo:
        cabecera = archivo.readline()
    separador = '\t' if cabecera.count('\t') > cabecera.count(';') else ';'
    columnas = [c.strip() for c in next(csv.reader([cabecera], delimiter=separador), [])]
    if not columnas or len(set(columnas)) != len(columnas):
        raise ValueError('La cabecera está vacía o contiene columnas duplicadas.')
    return separador, columnas


def _bloques(ruta, codificacion):
    separador, columnas = _formato(ruta, codificacion)
    with warnings.catch_warnings():
        warnings.simplefilter('error', pd.errors.ParserWarning)
        yield from _leer_bloques(ruta, codificacion, separador, columnas)


def _leer_bloques(ruta, codificacion, separador, columnas):
    with pd.read_csv(ruta, sep=separador, encoding=codificacion,
                     dtype='string', chunksize=100000, keep_default_na=False,
                     index_col=False, on_bad_lines='error') as lector:
        for bloque in lector:
            bloque.columns = columnas
            if bloque.isna().any().any():
                raise ValueError('Hay registros con un número insuficiente de columnas.')
            yield bloque


def leer_tabla(ruta):
    for codificacion in ('utf-8-sig', 'cp1252'):
        try:
            bloques = list(_bloques(ruta, codificacion))
            return pd.concat(bloques, ignore_index=True) if bloques else pd.DataFrame()
        except UnicodeDecodeError:
            continue
    raise ValueError('No se puede leer el archivo como UTF-8 ni CP1252.')


@st.cache_data(max_entries=64, show_spinner=False)
def consultar_coordenada(ruta, modificacion, x, y):
    """Devuelve todas las coincidencias exactas, en el orden del CSV.

    La fecha de modificación invalida la caché. Se conserva el texto original
    de identificadores, periodos y diagnosis; solo se convierten X/Y al filtrar.
    """
    if Path(ruta).name.casefold() == 'diagnosisfvn_mm20.csv':
        from indice_diagnosis import consultar_xy_indexado
        return consultar_xy_indexado(ruta, x, y)
    for codificacion in ('utf-8-sig', 'cp1252'):
        encontrados = []
        columnas = []
        try:
            for bloque in _bloques(ruta, codificacion):
                columnas = bloque.columns
                nombres = {nombre_normalizado(c): c for c in columnas}
                cx = nombres.get('x', nombres.get('xetrs89'))
                cy = nombres.get('y', nombres.get('yetrs89'))
                if cx is None or cy is None:
                    raise ValueError('Faltan las columnas X/Y o X_ETRS89/Y_ETRS89.')
                xx = pd.to_numeric(bloque[cx].str.strip().str.replace(',', '.', regex=False), errors='coerce')
                yy = pd.to_numeric(bloque[cy].str.strip().str.replace(',', '.', regex=False), errors='coerce')
                mascara = np.isfinite(xx) & np.isfinite(yy) & xx.eq(float(x)) & yy.eq(float(y))
                if mascara.any():
                    encontrados.append(bloque.loc[mascara].copy())
            return pd.concat(encontrados, ignore_index=True) if encontrados else pd.DataFrame(columns=columnas)
        except UnicodeDecodeError:
            continue
    raise ValueError('No se puede leer el archivo como UTF-8 ni CP1252.')


@st.cache_data(max_entries=64, show_spinner=False)
def consultar_nombre(ruta, modificacion, nombre):
    """Consulta las posiciones indexadas de Nombre sin recorrer el CSV."""
    from indice_clima import consultar_nombre_indexado
    if not str(nombre).strip():
        raise ValueError('El Nombre del punto no puede estar vacío.')
    return consultar_nombre_indexado(ruta, nombre)
