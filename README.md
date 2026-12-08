# SILVACLIM · Demo

Prueba de la consulta fitoclimática mediante Streamlit, con una muestra real extraída del proyecto SILVACLIM. Incluye selección de puntos, periodos disponibles, climodiagramas, diagnosis y descarga de resultados.

El proyecto está preparado para un repositorio propio en GitHub y su despliegue en Streamlit Community Cloud. GitHub Pages no ejecuta esta aplicación Python.

## Probar la aplicación

Selecciona una **Zona de prueba** en la barra lateral. La aplicación sitúa el mapa en esa zona y consulta su punto central. También puedes pulsar en los puntos cercanos del mapa. El selector de periodos actualiza el climodiagrama con los registros del punto.

La cobertura se limita a pequeños grupos de puntos de Baleares, La Rioja, el centro peninsular, Asturias, Galicia y Andalucía. `muestra.json` detalla los puntos y registros incluidos. Las diagnosis se muestran cuando hay coincidencias exactas de coordenadas en sus tablas; no se generan coincidencias artificiales.

## Publicar desde GitHub

1. Crea un repositorio propio, por ejemplo `atejadav65/silvaclim`, y sube **el contenido de esta carpeta** a su raíz. Conserva los archivos de configuración y las subcarpetas `datos` y `datos/diagnosis`. No subas el ZIP como sustituto de sus archivos.
2. Accede a [Streamlit Community Cloud](https://share.streamlit.io/) con la cuenta de GitHub que puede acceder al repositorio.
3. Pulsa **Create app**, selecciona el repositorio y la rama `main`, e indica `app.py` como archivo de entrada. En las opciones avanzadas utiliza Python **3.13**.
4. Despliega la aplicación. La dirección pública o privada de la demo será la que devuelva Streamlit. Configura quién puede acceder desde sus opciones de compartir.

La muestra y su código se publican con los permisos de visibilidad del repositorio y de la aplicación que elijas.

## Ejecutar localmente

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m streamlit run app.py
```

## Datos y rendimiento

La muestra conserva los nombres de archivo del proyecto principal. El enlace entre la malla y los datos mensuales es el campo `Nombre`. Las diagnosis se consultan por coordenadas exactas. Se conserva el sistema de coordenadas del proyecto, EPSG:25830.

El primer acceso prepara un pequeño índice local de la muestra. Los registros del punto se mantienen en la sesión para cambiar de periodo sin releer el CSV. El mapa limita los puntos enviados según la vista y el zoom.

Los CSV completos de decenas de GB, los índices originales, las copias de seguridad y el entorno virtual no forman parte de esta demo. Los índices generados se excluyen de Git mediante `.gitignore`.

Esta prueba permite comprobar el funcionamiento con una muestra. Para estimar la capacidad del sistema completo en IONOS hay que probar el conjunto real y la concurrencia en el servidor de destino.
