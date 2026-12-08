from pathlib import Path
import sys
import csv
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indice_clima import consultar_nombre_indexado
from puntos_rapidos import preparar_geometria, seleccionar_vista
from climodiagrama import normalizar_clima, datos_mensuales


def test_indice_nombre_conserva_periodos_y_ceros(tmp_path):
    ruta = tmp_path / 'mensual.csv'
    with ruta.open('w', encoding='utf-8-sig', newline='') as archivo:
        escritor = csv.writer(archivo, delimiter=';')
        escritor.writerows([
            ['Nombre','Periodo','Texto'], ['001','1951','Árbol'],
            ['002','1951','Texto; con separador'], ['001','1952','Otra fila'],
        ])
    resultado = consultar_nombre_indexado(str(ruta), '001')
    assert resultado['Periodo'].tolist() == ['1951', '1952']
    assert consultar_nombre_indexado(str(ruta), '1').empty


def test_vista_filtra_sin_cambiar_la_malla():
    puntos = pd.DataFrame({'X':[-4,-3,2], 'Y':[40,41,39]})
    geometria = preparar_geometria.__wrapped__('test', 'EPSG:4326', puntos)
    original = geometria.copy()
    assert len(seleccionar_vista(geometria, (-5,39,-2,42), zoom=18)) == 2
    assert len(seleccionar_vista(geometria, None, zoom=20, max_puntos=1)) == 1
    np.testing.assert_array_equal(geometria, original)


def test_muestra_mensual_es_valida():
    ruta = Path(__file__).resolve().parents[1] / 'datos' / 'DatosTermoPluvimetricos.csv'
    tabla = pd.read_csv(ruta, sep=';', encoding='utf-8-sig', dtype='string', nrows=56)
    assert not tabla.empty
    for _, fila in normalizar_clima(tabla).iterrows():
        assert len(datos_mensuales(fila)) == 12
