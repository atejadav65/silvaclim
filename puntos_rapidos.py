"""Enviar al navegador una vista acotada de la malla, dibujada en Canvas."""
import base64

from branca.element import MacroElement, Template
import numpy as np
from pyproj import Transformer
import streamlit as st


@st.cache_resource(max_entries=2, show_spinner=False)
def preparar_geometria(version, crs, _puntos):
    xy = _puntos[["X", "Y"]].to_numpy(dtype=float)
    xy = xy[np.isfinite(xy).all(axis=1)]
    if not len(xy):
        return np.empty((0, 2), dtype='<u4')
    transformar = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = transformar.transform(xy[:, 0], xy[:, 1])
    validos = np.isfinite(lon) & np.isfinite(lat) & (np.abs(lat) < 85.05112878) & (np.abs(lon) <= 180)
    lon, lat = lon[validos], lat[validos]
    # Coordenadas normalizadas Web Mercator; precisión mundial de ~1 cm.
    radianes = np.deg2rad(lat)
    mundo = np.column_stack((
        (lon + 180) / 360,
        (1 - np.log(np.tan(np.pi / 4 + radianes / 2)) / np.pi) / 2,
    ))
    empaquetados = np.rint(np.clip(mundo, 0, 1) * 4294967295).astype("<u4")
    # Ordenar por X permite acotar cada vista sin recorrer toda la malla.
    empaquetados = empaquetados[np.argsort(empaquetados[:, 0], kind='stable')]
    empaquetados.setflags(write=False)
    return empaquetados


def limites_de_vista(bounds):
    """Convierte los límites de Leaflet en una clave inmutable de caché."""
    try:
        sw, ne = bounds['_southWest'], bounds['_northEast']
        limites = tuple(float(v) for v in (sw['lng'], sw['lat'], ne['lng'], ne['lat']))
        if not np.isfinite(limites).all() or limites[1] >= limites[3]:
            return None
        return tuple(round(v, 6) for v in limites)
    except (TypeError, KeyError, ValueError):
        return None


def _y_mercator(latitud):
    rad = np.deg2rad(np.clip(latitud, -85.05112878, 85.05112878))
    return (1 - np.log(np.tan(np.pi / 4 + rad / 2)) / np.pi) / 2


def seleccionar_vista(geometria, limites, zoom=6, max_puntos=20000):
    """Filtra la vista y conserva un punto real por celda de pantalla."""
    if max_puntos < 1:
        raise ValueError('max_puntos debe ser positivo.')
    if not len(geometria):
        return geometria
    maximo = 4294967295
    if limites is None:
        candidatos = geometria
    else:
        oeste, sur, este, norte = limites
        amplitud = este - oeste
        if amplitud < 0:
            amplitud %= 360
        if amplitud >= 360:
            tramos = [(0.0, 1.0)]
        else:
            x0 = ((oeste + 180) % 360) / 360
            x1 = x0 + amplitud / 360
            tramos = [(x0, min(x1, 1.0))]
            if x1 > 1:
                tramos.append((0.0, x1 - 1))
        partes = []
        y0, y1 = _y_mercator(norte) * maximo, _y_mercator(sur) * maximo
        for x0, x1 in tramos:
            # Un entero de margen compensa el redondeo de coordenadas.
            inicio = np.searchsorted(geometria[:, 0], x0 * maximo - 1, side='left')
            fin = np.searchsorted(geometria[:, 0], x1 * maximo + 1, side='right')
            franja = geometria[inicio:fin]
            partes.append(franja[(franja[:, 1] >= y0 - 1) & (franja[:, 1] <= y1 + 1)])
        candidatos = np.concatenate(partes) if partes else geometria[:0]
    if not len(candidatos):
        return candidatos
    zoom = float(np.clip(zoom if zoom is not None else 6, 0, 22))
    # Separación mínima de unos 6 píxeles a este zoom, siempre en servidor.
    celda = max(1, int(np.ceil(6 * maximo / (256 * 2 ** zoom))))
    while True:
        ancho = maximo // celda + 1
        claves = (candidatos[:, 0].astype(np.uint64) // celda) * ancho
        claves += candidatos[:, 1].astype(np.uint64) // celda
        _, indices = np.unique(claves, return_index=True)
        if len(indices) <= max_puntos:
            return candidatos[indices]
        celda = max(celda + 1, int(np.ceil(celda * max(1.1, np.sqrt(len(indices) / max_puntos)))))


@st.cache_data(max_entries=64, show_spinner=False)
def preparar_puntos(version, crs, _puntos, limites=None, zoom=6, max_puntos=20000):
    geometria = preparar_geometria(version, crs, _puntos)
    vista = seleccionar_vista(geometria, limites, zoom, max_puntos)
    contenido = base64.b64encode(vista.tobytes()).decode('ascii')
    return contenido, int(len(vista))


class NubeCanvas(MacroElement):
    _template = Template(r"""
    {% macro script(this, kwargs) %}
    (function () {
        // Descartar referencias a grupos que el componente ya ha retirado.
        window.feature_group = (window.feature_group || []).filter(function (grupo) {
            return !!grupo._map;
        });
        var mapa = {{ this._parent.get_name() }};
        var binario = atob({{ this.contenido | tojson }});
        var bytes = new Uint8Array(binario.length);
        for (var i = 0; i < binario.length; i++) bytes[i] = binario.charCodeAt(i);
        var datos = new DataView(bytes.buffer);
        var cantidad = {{ this.cantidad }};
        var color = {{ this.color | tojson }};
        var radioBase = {{ this.radio }};
        var nombrePane = {{ this.get_name() | tojson }};

        var Capa = L.Layer.extend({
            onAdd: function (map) {
                this._map = map;
                var pane = map.createPane(nombrePane);
                pane.style.zIndex = '450';
                pane.style.pointerEvents = 'none';
                this._canvas = L.DomUtil.create('canvas', 'leaflet-zoom-hide', pane);
                this._canvas.style.pointerEvents = 'none';
                this._canvas.style.position = 'absolute';
                this._programar = this._programar.bind(this);
                map.on('moveend zoomend resize', this._programar);
                this._programar();
            },
            onRemove: function (map) {
                map.off('moveend zoomend resize', this._programar);
                if (this._frame) cancelAnimationFrame(this._frame);
                if (this._canvas && this._canvas.parentNode) {
                    this._canvas.parentNode.removeChild(this._canvas);
                }
                var pane = map.getPane(nombrePane);
                if (pane && pane.parentNode) pane.parentNode.removeChild(pane);
                delete map._panes[nombrePane];
                this._map = null;
            },
            _programar: function () {
                if (this._frame) return;
                var self = this;
                this._frame = requestAnimationFrame(function () {
                    self._frame = null;
                    self._dibujar();
                });
            },
            _dibujar: function () {
                if (!this._map) return;
                var map = this._map;
                var radio = Math.max(
                        1,
                        Math.min(
                            6,
                            radioBase * Math.pow(1.25, map.getZoom() - 8)
                        )
                    );
                var size = map.getSize();
                if (size.x <= 0 || size.y <= 0) return;
                var canvas = this._canvas;
                var dpr = Math.min(window.devicePixelRatio || 1, 2);
                var ancho = Math.round(size.x * dpr);
                var alto = Math.round(size.y * dpr);
                if (canvas.width !== ancho || canvas.height !== alto) {
                    canvas.width = ancho;
                    canvas.height = alto;
                    canvas.style.width = size.x + 'px';
                    canvas.style.height = size.y + 'px';
                }
                L.DomUtil.setPosition(canvas, map.containerPointToLayerPoint([0, 0]));
                var ctx = canvas.getContext('2d');
                ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
                ctx.clearRect(0, 0, size.x, size.y);
                ctx.fillStyle = color;
                ctx.globalAlpha = 0.9;
                var escala = map.options.crs.scale(map.getZoom()) / 4294967295;
                var origen = map.getPixelBounds().min;
                // Evitar repintar puntos que se solapan en la misma celda de pantalla.
                // El servidor actualiza la vista al desplazar o acercar el mapa.
                var celda = Math.max(1, Math.floor(radio));
                var columnas = Math.ceil((size.x + 2 * radio) / celda) + 1;
                var filas = Math.ceil((size.y + 2 * radio) / celda) + 1;
                var ocupado = new Uint8Array(columnas * filas);
                ctx.beginPath();
                for (var j = 0; j < cantidad; j++) {
                    var px = datos.getUint32(j * 8, true) * escala - origen.x;
                    var py = datos.getUint32(j * 8 + 4, true) * escala - origen.y;
                    if (px < -radio || py < -radio || px > size.x + radio || py > size.y + radio) continue;
                    var cx = Math.floor((px + radio) / celda);
                    var cy = Math.floor((py + radio) / celda);
                    var indice = cy * columnas + cx;
                    if (ocupado[indice]) continue;
                    ocupado[indice] = 1;
                    ctx.moveTo(px + radio, py);
                    ctx.arc(px, py, radio, 0, Math.PI * 2);
                }
                ctx.fill();
            }
        });
        new Capa().addTo(mapa);
    })();
    {% endmacro %}
    """)

    def __init__(self, contenido, cantidad, color, radio):
        super().__init__()
        self._name = "PuntosTFCanvas"
        self.contenido = contenido
        self.cantidad = cantidad
        self.color = color
        self.radio = float(radio)


def dibujar_puntos_rapidos(mapa, puntos, version, color="orange", radio=2, crs="EPSG:25830",
                          limites=None, zoom=6, max_puntos=20000):
    """Version debe cambiar si cambian los puntos (p. ej. ruta + mtime del CSV)."""
    if radio <= 0 or radio > 20:
        raise ValueError("El radio debe estar entre 0 y 20 píxeles.")
    contenido, cantidad = preparar_puntos(str(version), crs, puntos, limites, zoom, max_puntos)
    if cantidad:
        NubeCanvas(contenido, cantidad, color, radio).add_to(mapa)
    return cantidad
