"""Índice X/Y de posiciones del CSV de diagnosis; conserva el texto original."""
from pathlib import Path
import codecs
import csv
import io
import json
import math
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
import pandas as pd

_LOCK = threading.RLock()


@contextmanager
def _bloqueo_archivo(indice, progreso, total):
    """Evita preparar dos índices a la vez desde procesos distintos."""
    with indice.with_name(indice.name + '.lock').open('a+b') as archivo:
        if archivo.seek(0, 2) == 0:
            archivo.write(b'0')
            archivo.flush()
        if os.name == 'nt':
            import msvcrt
            while True:
                try:
                    archivo.seek(0)
                    msvcrt.locking(archivo.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno not in (11, 13):
                        raise
                    if progreso:
                        progreso(0, total, 'Otra sesión está preparando el índice; esperando…')
                    time.sleep(1)
            try:
                yield
            finally:
                archivo.seek(0)
                msvcrt.locking(archivo.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(archivo.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(archivo.fileno(), fcntl.LOCK_UN)


def _numero(valor):
    try:
        numero = float(valor.strip().replace(',', '.'))
        return numero if math.isfinite(numero) else None
    except (ValueError, AttributeError):
        return None


def _firma(ruta):
    estado = ruta.stat()
    return {'version': 1, 'tamano': estado.st_size, 'fecha': estado.st_mtime_ns}


def _conexion(indice):
    return sqlite3.connect(indice.as_uri() + '?mode=ro', uri=True)


def _vigente(indice, firma):
    if not indice.is_file():
        return False
    conexion = None
    try:
        conexion = _conexion(indice)
        fila = conexion.execute("SELECT valor FROM metadatos WHERE clave='firma'").fetchone()
        return fila is not None and json.loads(fila[0]) == firma
    except (sqlite3.Error, ValueError):
        return False
    finally:
        if conexion is not None:
            conexion.close()


def _formato(ruta):
    with ruta.open('rb') as archivo:
        muestra = archivo.read(1024 * 1024)
    for encoding in ('utf-8-sig', 'cp1252'):
        try:
            codecs.getincrementaldecoder(encoding)().decode(muestra, final=False)
            texto = muestra.split(b'\n', 1)[0].decode(encoding)
            separador = '\t' if texto.count('\t') > texto.count(';') else ';'
            columnas = [c.strip() for c in next(csv.reader([texto], delimiter=separador))]
            if len(set(columnas)) != len(columnas):
                raise ValueError('La tabla mensual contiene columnas duplicadas.')
            normalizadas = [c.casefold().replace('_', '') for c in columnas]
            ix = next((i for i, c in enumerate(normalizadas) if c in ('x', 'xetrs89')), None)
            iy = next((i for i, c in enumerate(normalizadas) if c in ('y', 'yetrs89')), None)
            if ix is None or iy is None:
                raise ValueError('Faltan las columnas X/Y o X_ETRS89/Y_ETRS89.')
            return encoding, separador, columnas, (ix, iy)
        except UnicodeDecodeError:
            continue
    raise ValueError('No se reconoce la codificación de la tabla mensual.')


class _Lineas:
    def __init__(self, entrada, encoding):
        self.entrada, self.encoding = entrada, encoding

    def __iter__(self):
        return self

    def __next__(self):
        linea = self.entrada.readline()
        if not linea:
            raise StopIteration
        return linea.decode(self.encoding)


def preparar_indice_xy(ruta_texto, progreso=None, carpeta_indice=None):
    """Una preparación por versión del CSV; publica el índice al terminar."""
    ruta = Path(ruta_texto).resolve()
    indice = (Path(carpeta_indice).resolve() if carpeta_indice else ruta.parent) / (ruta.name + '.xy.sqlite3')
    if _vigente(indice, _firma(ruta)):
        return indice
    with _LOCK, _bloqueo_archivo(indice, progreso, ruta.stat().st_size):
        firma = _firma(ruta)
        if _vigente(indice, firma):
            return indice
        encoding, separador, columnas, posicion = _formato(ruta)
        temporal = indice.with_name(indice.name + '.' + uuid.uuid4().hex + '.tmp')
        conexion = None
        try:
            conexion = sqlite3.connect(temporal)
            conexion.execute('PRAGMA journal_mode=OFF')
            conexion.execute('PRAGMA synchronous=OFF')
            conexion.execute('PRAGMA cache_size=-65536')
            conexion.execute('PRAGMA temp_store=FILE')
            conexion.execute('CREATE TABLE tramos (x REAL, y REAL, inicio INTEGER, fin INTEGER)')
            conexion.execute('CREATE TABLE metadatos (clave TEXT PRIMARY KEY, valor TEXT)')
            pendientes = []
            anterior = None
            filas = 0
            ultimo_aviso = 0
            if progreso:
                progreso(0, firma['tamano'], 'Leyendo el CSV para preparar el índice…')
            with ruta.open('rb', buffering=4 * 1024 * 1024) as entrada:
                entrada.readline()
                delimitador = separador.encode('ascii')
                while True:
                    inicio = entrada.tell()
                    linea = entrada.readline()
                    if not linea:
                        break
                    if not linea.strip():
                        continue
                    if b'"' not in linea:
                        if linea.count(delimitador) != len(columnas) - 1:
                            raise ValueError(f'Número incorrecto de columnas en el byte {inicio}.')
                        campos = linea.split(delimitador, max(posicion) + 1)
                        xy = tuple(_numero(campos[i].decode(encoding)) for i in posicion)
                    else:
                        entrada.seek(inicio)
                        fila = next(csv.reader(_Lineas(entrada, encoding), delimiter=separador, strict=True))
                        if len(fila) != len(columnas):
                            raise ValueError(f'Número incorrecto de columnas en el byte {inicio}.')
                        xy = tuple(_numero(fila[i]) for i in posicion)
                    fin = entrada.tell()
                    if None in xy:
                        if anterior:
                            pendientes.append(anterior)
                            anterior = None
                    elif anterior and anterior[:2] == xy and anterior[3] == inicio:
                        anterior = (*xy, anterior[2], fin)
                    else:
                        if anterior:
                            pendientes.append(anterior)
                        anterior = (*xy, inicio, fin)
                    if len(pendientes) >= 50000:
                        conexion.executemany('INSERT INTO tramos VALUES (?, ?, ?, ?)', pendientes)
                        pendientes.clear()
                        conexion.commit()
                    filas += 1
                    if progreso and fin - ultimo_aviso >= 64 * 1024 * 1024:
                        progreso(fin, firma['tamano'], 'Leyendo el CSV para preparar el índice…')
                        ultimo_aviso = fin
                if anterior:
                    pendientes.append(anterior)
                conexion.executemany('INSERT INTO tramos VALUES (?, ?, ?, ?)', pendientes)
            if _firma(ruta) != firma:
                raise ValueError('El CSV ha cambiado durante la preparación; vuelve a intentarlo.')
            if progreso:
                progreso(firma['tamano'], firma['tamano'], 'Creando el índice de búsqueda por X/Y…')
            conexion.execute('CREATE INDEX por_xy ON tramos (x, y)')
            conexion.executemany('INSERT INTO metadatos VALUES (?, ?)', [
                ('firma', json.dumps(firma)), ('columnas', json.dumps(columnas)),
                ('encoding', encoding), ('separador', separador), ('registros', str(filas)),
            ])
            conexion.commit()
            conexion.close()
            conexion = None
            os.replace(temporal, indice)
            return indice
        finally:
            if conexion is not None:
                conexion.close()
            if temporal.exists():
                temporal.unlink()


def consultar_xy_indexado(ruta_texto, x, y, carpeta_indice=None):
    x, y = _numero(str(x)), _numero(str(y))
    if x is None or y is None:
        raise ValueError("La consulta requiere coordenadas finitas.")
    ruta = Path(ruta_texto).resolve()
    firma = _firma(ruta)
    indice = preparar_indice_xy(str(ruta), carpeta_indice=carpeta_indice)
    conexion = _conexion(indice)
    try:
        metadatos = dict(conexion.execute('SELECT clave, valor FROM metadatos'))
        tramos = conexion.execute('SELECT inicio, fin FROM tramos WHERE x=? AND y=? ORDER BY inicio', (x, y)).fetchall()
    finally:
        conexion.close()
    registros = []
    with ruta.open('rb') as entrada:
        for inicio, fin in tramos:
            entrada.seek(inicio)
            texto = entrada.read(fin - inicio).decode(metadatos['encoding'])
            registros.extend(fila for fila in csv.reader(io.StringIO(texto), delimiter=metadatos['separador'], strict=True) if fila)
    if _firma(ruta) != firma:
        raise ValueError('El CSV ha cambiado durante la consulta; vuelve a intentarlo.')
    return pd.DataFrame(registros, columns=json.loads(metadatos['columnas']), dtype='string')
