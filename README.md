# Regresión lineal vectorizada en WebGPU vs. TensorFlow

Proyecto final de la Maestría en Inteligencia Artificial (TecNM, Gustavo A. Madero).
Implementa descenso de gradiente por lotes completos para regresión lineal en **WebGPU (WGSL)**, sin librerías de aprendizaje automático, y lo compara en la misma máquina contra **TensorFlow.js** (backends WebGPU y WebGL) y contra **NumPy y TensorFlow en CPU** (Python).

Actualización por época: θ := θ − (α/N) · X̃ᵀ(X̃θ − y), con X̃ = [X, 1].

## Resultados principales

Equipo de pruebas: Intel Core i7-6600U, 16 GB de RAM, Intel HD Graphics 520 (integrada), Windows 10, Edge. Tiempos por época con el protocolo por lotes (ver «Protocolo de medición»).

- **Precisión:** MSE y R² idénticos en las seis implementaciones y en los ocho conjuntos de datos (MSE = 0.39868 en California Housing).
- **Frente a TensorFlow.js:** WebGPU nativo (variante transpuesta) es de 2.55× a 8.37× más rápido que su backend WebGPU y de 2.90× a 11.19× más rápido que WebGL.
- **Frente a CPU:** no se alcanza un punto de quiebre en ningún tamaño probado (aceleración máxima 0.80× contra NumPy y 1.10× contra TensorFlow CPU).
- **Disposición de memoria:** guardar X transpuesta reduce el tiempo por época 1.37× con D = 50 y 1.41× con D = 100.

El detalle, las tablas y la discusión están en el artículo (`articulo/`).

## Requisitos

- Python 3.12 (probado con 3.12.7) y las librerías de `requirements.txt`.
- Un navegador con WebGPU (Microsoft Edge o Google Chrome recientes).
- Conexión a internet: `datos_reales.py` descarga California Housing y `tfjs.html` carga TensorFlow.js desde un CDN.

## Estructura del repositorio

```text
main.py                 Datos sintéticos + baselines de Python (NumPy, TensorFlow CPU)
datos_reales.py         Prepara California Housing en el mismo formato binario fp32
convergencia.py         Curvas de MSE por época de los baselines de Python
index.html              WebGPU, X transpuesta (D × N)
index_v1_filas.html     WebGPU, X por filas (N × D)
tfjs.html               TensorFlow.js (backends WebGPU y WebGL)
analisis.py             Une los CSV, calcula speedup y punto de quiebre y genera las figuras
requirements.txt        Dependencias con versiones fijas
resultados_*.csv        Tiempos medidos (corrida final)
convergencia_*.csv      MSE por época de cada plataforma
tabla_*.csv, fig_*.png  Tablas y figuras generadas por analisis.py
articulo/               Artículo en formato Springer LNCS (Typst y PDF)
```

Los datos (`datos/`) no se suben al repositorio por su tamaño (≈ 100 MB): se regeneran con los pasos de abajo y, por la semilla fija (42), son siempre los mismos.

## Cómo reproducir los experimentos

Todos los comandos se ejecutan desde la carpeta raíz del proyecto (Windows).

**1. Entorno y datos**

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python datos_reales.py
python main.py
```

`python main.py` genera los datos sintéticos en `datos/`, ejecuta los baselines de Python y escribe `resultados_Laptop_i7-6600U.csv`. Tarda varios minutos (7 conjuntos × 5 repeticiones × 200 épocas). Para una prueba rápida, baja `REPS` en `main.py`.

**2. Convergencia de los baselines de Python**

```
python convergencia.py
```

**3. Experimentos en el navegador**

Abre otra terminal en la misma carpeta, con el entorno activado:

```
python -m http.server 8000
```

En Edge o Chrome abre, uno por uno, y pulsa **Ejecutar benchmark** y luego **Descargar CSV**:

- `http://localhost:8000/index_v1_filas.html`
- `http://localhost:8000/index.html`
- `http://localhost:8000/tfjs.html`

Mueve los CSV descargados a la carpeta raíz. Deben llamarse `resultados_WebGPU_filas.csv`, `convergencia_WebGPU_filas.csv`, `resultados_WebGPU_transpuesta.csv`, `convergencia_WebGPU_transpuesta.csv`, `resultados_tfjs_v2.csv` y `convergencia_tfjs.csv`.

**4. Análisis**

```
python analisis.py
```

Imprime las tablas de tiempos, el speedup y el punto de quiebre, y genera `tabla_tiempos.csv`, `tabla_speedup_*.csv`, `fig_tiempos.png`, `fig_speedup.png` y `fig_convergencia.png`.

## Protocolo de medición

- **Reglas comunes:** fp32, θ inicial en ceros, α = 0.1, 200 épocas y los mismos archivos de datos en las tres plataformas.
- **Datos:** sintéticos (y = Xw + b + ruido, ruido ~ N(0, 0.1²)) con N ∈ {10³, 10⁴, 10⁵, 10⁶} y D = 10, y con D ∈ {2, 10, 50, 100} y N = 10⁵; y California Housing (N = 20 640, D = 8), estandarizado.
- **Tiempo por época:** mediana de 5 repeticiones del bloque completo de 200 épocas dividido entre 200, tras un calentamiento descartado.
- **Sincronización:** una espera por época y, como protocolo principal, una espera cada 20 épocas (con 200 épocas en un solo envío, Windows reinició la GPU: `DXGI_ERROR_DEVICE_HUNG`).
- **Aparte:** tiempo de la primera época (warm-up), transferencia al dispositivo y compilación de shaders. La curva de convergencia se mide en una corrida aparte, sin cronómetro.
- **Punto de quiebre:** el tamaño donde el speedup S = T_ref / T_webgpu cruza 1, interpolado en escala log-log y aceptado solo si S > 1.2 en algún punto.

Para que las mediciones sean estables: conecta el cargador, cierra otras aplicaciones y no cambies de pestaña mientras corre el benchmark.

## Limitaciones

- TensorFlow en Windows nativo solo usa CPU; por eso el baseline de Python es de CPU.
- Todas las mediciones son de una sola máquina con GPU integrada. No se probó una GPU dedicada.
- El tiempo de compilación de shaders de WebGPU es de ≈ 5–10 ms con la caché del controlador activa, pero de ≈ 164–172 ms en la primera carga de la página o tras modificar el shader. Los tiempos totales del artículo suponen la caché activa.

