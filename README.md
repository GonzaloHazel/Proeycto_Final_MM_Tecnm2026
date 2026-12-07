# Regresión lineal vectorizada en WebGPU vs. TensorFlow

## Proyecto final de la Maestría en Inteligencia Artificial

Este proyecto compara qué tan rápido se puede entrenar un modelo de **regresión lineal** en distintas plataformas: WebGPU nativo desde el navegador, TensorFlow.js y Python.

Las tres implementaciones trabajan bajo las mismas condiciones: usan los mismos conjuntos de datos, comienzan con los mismos valores iniciales y tienen los mismos parámetros de entrenamiento. Así, la comparación de rendimiento es justa.

El entrenamiento se realiza mediante **descenso de gradiente**, un método que ajusta poco a poco los parámetros del modelo para reducir el error de sus predicciones.

## Objetivo de la comparación

Más allá de identificar qué plataforma obtiene el menor tiempo, el propósito es entender cómo influye el tamaño del problema en el rendimiento de cada alternativa.

Una GPU es muy eficiente procesando grandes cantidades de datos en paralelo, pero preparar y transferir la información también cuesta tiempo. Con conjuntos de datos pequeños, ese costo adicional puede hacer que una ejecución en CPU sea competitiva o incluso más rápida. Por eso la comparación considera el tiempo de entrenamiento, la precisión final del modelo y el costo de mover los datos entre la memoria principal y el dispositivo de procesamiento.

### Plataformas que se comparan

| Plataforma | Estado actual |
|---|---|
| WebGPU nativo (WGSL, desde el navegador) | Pendiente de implementar (`index.html`) |
| TensorFlow.js (backend WebGPU/WebGL) | Pendiente de implementar |
| Python: NumPy y TensorFlow (CPU) | Implementado (`main.py`) |



## Requisitos

- Python 3.12 (probado con la versión 3.12.7).
- Las bibliotecas de `requirements.txt`: NumPy, pandas, Matplotlib y TensorFlow.
- Para las pruebas con WebGPU, un navegador compatible. Se recomienda una versión reciente de Microsoft Edge o Google Chrome.

## Cómo ejecutar la versión de Python

Desde la carpeta principal del proyecto, en Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Primero se crea un entorno virtual para mantener separadas las dependencias, después se instalan las bibliotecas y se ejecuta el archivo principal.

### ¿Qué hace `main.py`?

1. **Genera los conjuntos de datos:** crea los datos sintéticos en la carpeta `datos/`, como `float32` y con una semilla fija (`42`), para que las pruebas se repitan con los mismos datos.
2. **Entrena los modelos:** ejecuta la regresión lineal con NumPy y con TensorFlow.
3. **Mide los tiempos:** registra cuánto tarda cada implementación.
4. **Guarda los resultados:** genera un archivo CSV con las mediciones y una gráfica del tiempo por época.

La ejecución completa tarda varios minutos: son 7 conjuntos de datos, con 5 repeticiones y 200 épocas por repetición. Para una prueba rápida, se puede reducir el valor de `REPS` dentro de `main.py`.

## Conjuntos de datos

Para que la comparación sea controlada, se usan **datos sintéticos**, generados artificialmente para el experimento. Siguen este modelo:

$$y = Xw + b + \text{ruido}$$

La matriz de entrada sigue una distribución normal estándar:

$$X \sim N(0,1)$$

El ruido sigue una normal con media 0 y desviación estándar 0.1:

$$\text{ruido} \sim N(0, 0.1^2)$$

Como los datos llevan ruido, el modelo no puede llegar a un error de cero. El **error cuadrático medio (MSE)** mínimo esperado es aproximadamente `0.01`. El MSE mide, en promedio, qué tan alejadas están las predicciones de los valores reales: cuanto menor sea, mejor el ajuste.

Los datos no se incluyen en el repositorio porque ocupan unos 100 MB. `main.py` los genera cuando no existen, y como la semilla es fija, siempre produce los mismos valores.

### Tamaños de los conjuntos de datos

| Tipo de prueba | N (filas) | D (características) |
|---|---|---|
| Escala de instancias | 1,000; 10,000; 100,000; 1,000,000 | 10 |
| Escala de características | 100,000 | 2; 10; 50; 100 |

- **N (filas o instancias):** cuántos ejemplos contiene el conjunto de datos.
- **D (características):** cuántas variables de entrada tiene cada ejemplo.

La primera prueba aumenta los ejemplos con las características fijas. La segunda mantiene los ejemplos y aumenta las características. Así se observa cómo afecta cada dimensión al tiempo de entrenamiento.

Cada conjunto se guarda en `datos/` con tres archivos:

- `sint_N{N}_D{D}_X.bin`: la matriz de características `X`.
- `sint_N{N}_D{D}_y.bin`: los valores objetivo `y`.
- `sint_N{N}_D{D}_meta.json`: los metadatos del conjunto.

Los archivos `.bin` guardan los valores en formato binario `float32`.

## Protocolo de medición

Las tres plataformas deben seguir el mismo protocolo. De lo contrario, una podría parecer más rápida solo porque no se mide parte de su trabajo, como la transferencia de datos o la ejecución real en la GPU.

### Configuración común

| Parámetro | Valor |
|---|---|
| Tipo de dato | `float32` (precisión de 32 bits) |
| Inicialización de θ | Todos los parámetros comienzan en cero |
| Tasa de aprendizaje (α) | 0.1 |
| Número de épocas | 200 |
| Repeticiones | 5 |

### Qué se mide

- **Tiempo por época:** se mide el bloque completo de 200 épocas y se divide entre 200.
- **Mediana y desviación estándar:** de las 5 repeticiones se reporta la mediana, que reduce la influencia de ejecuciones inusualmente lentas o rápidas, y la desviación estándar (`ms_epoca_std`), que muestra cuánto varían los tiempos.
- **Calentamiento (warm-up):** antes de medir, se ejecuta una fase de calentamiento cuyos tiempos se descartan. Además, se registra por separado el tiempo de la primera época; en TensorFlow incluye el trazado de la función con `tf.function`.
- **Transferencia de datos:** cuánto tarda la copia de `X` e `y` hacia el dispositivo, con la sincronización necesaria para asegurar que terminó.
- **Precisión del modelo:** al final de las 200 épocas se calculan el MSE y el coeficiente de determinación R², que indica qué tan bien explica el modelo la variación de los valores reales (más cerca de 1 es mejor).
- **Sincronización:** en cada época se espera a que el dispositivo termine antes de continuar. En TensorFlow se usa `.numpy()` para forzar esa espera.

## Equipo y entorno de pruebas

| Componente | Características |
|---|---|
| Procesador (CPU) | Intel Core i7-6600U, 2 núcleos y 4 hilos |
| Memoria RAM | 16 GB |
| GPU | Intel HD Graphics 520 integrada |
| Sistema operativo | Windows 10 |
| Navegador | Microsoft Edge, con WebGPU sobre D3D12 |

**Nota sobre TensorFlow en Windows:** TensorFlow ejecutado de forma nativa en Windows trabaja solo con la CPU. Por eso, el baseline de Python corresponde a una ejecución en CPU y no debe interpretarse como una medición de TensorFlow con GPU.

## Archivos principales del proyecto

```text
main.py                              Benchmark de Python: datos, NumPy, TensorFlow y gráfica
requirements.txt                     Dependencias con versiones fijas
resultados_Laptop_i7-6600U.csv       Resultados medidos del baseline de Python
tiempo_por_epoca.png                 Gráfica del tiempo por época
```
