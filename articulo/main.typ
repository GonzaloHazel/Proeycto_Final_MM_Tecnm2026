#import "@preview/fine-lncs:0.6.5": author, institute, lncs, proof, theorem
#set text(lang: "es")

// Rótulos en español (si la plantilla los escribe distinto, quedan en inglés sin dar error)
#show "Abstract.": [Resumen.]
#show "Keywords:": [Palabras clave:]

#let mi_inst = institute(
  "Tecnológico Nacional de México / Gustavo A. Madero",
  addr: "Ciudad de México, México",
  email: "M261131065@gamadero.tecnm.mx",
)

#show: lncs.with(
  title: "Implementación Vectorizada de Regresión Lineal en WebGPU y Evaluación de Rendimiento frente a TensorFlow",
  running-title: "Regresión Lineal Vectorizada en WebGPU",
  authors: (
    author("Gonzalo Hazel Nava Arenas", insts: (mi_inst)),
  ),
  abstract: [
    Ejecutar aprendizaje automático directamente en el navegador (*Edge Computing*) permite aprovechar la GPU del usuario sin servidores externos. Aunque existen librerías como TensorFlow.js, conviene medir cuánto rendimiento se gana o se pierde, por sobrecarga de sincronización y transferencia, al programar el cálculo directamente sobre WebGPU. Diseñamos e implementamos regresión lineal vectorizada con descenso de gradiente por lotes completos en WebGPU y WGSL, sin *frameworks* de aprendizaje automático, y evaluamos dos disposiciones de memoria (por filas y transpuesta). Comparamos rendimiento y precisión en `fp32` frente a TensorFlow.js (*backends* WebGPU y WebGL) y a NumPy y TensorFlow en CPU, con conjuntos sintéticos de $10^3$ a $10^6$ instancias y el conjunto real California Housing. En una laptop con GPU integrada (Intel HD Graphics 520), WebGPU nativo logra aceleraciones de $2.55 times$ a $8.37 times$ frente a TensorFlow.js WebGPU y de hasta $11.19 times$ frente a WebGL, y la disposición transpuesta reduce $28.9$ % el tiempo por época con $D = 100$. Frente a NumPy y TensorFlow en CPU no se alcanza un punto de quiebre (criterio $S > 1.2$) en ningún tamaño probado: la aceleración máxima es de $0.80 times$ y $1.10 times$, respectivamente. El ancho de banda efectivo de la GPU (≈ 4–5 GB/s) queda por debajo del de TensorFlow en CPU (≈ 11–19 GB/s), por lo que la regresión lineal por lotes, con ≈ 0.5 FLOP/byte, resulta muy sensible a la localidad de los datos y a la amortización de las esperas entre CPU y GPU.
  ],
  keywords: ("WebGPU", "WGSL", "Regresión Lineal", "Cómputo GPGPU en Navegador", "Benchmarking", "Edge Computing"),

  bibliography: bibliography("refs.bib", title: [Referencias]),
)

#set heading(supplement: [Sección])
#show figure.where(kind: table): set figure(supplement: [Tabla])
#show figure.where(kind: image): set figure(supplement: [Fig.])

= Introducción <sec:intro>

En los últimos años, el aprendizaje automático ejecutado del lado del cliente (*Edge Computing*) ha ganado mucho terreno al acercar el cómputo al origen de los datos @shi2016. Correr modelos directamente en el navegador del usuario reduce la latencia de red, evita costos de servidores y mantiene los datos locales sin necesidad de instalar Python o dependencias pesadas @shi2016 @ma2019. Hasta hace poco, la única vía estándar para acelerar cálculos en la web era WebGL @webgl2; sin embargo, WebGL nació pensado para renderizado gráfico y obliga a disfrazar las operaciones matriciales como texturas y *shaders* de fragmentos, lo que complica el manejo de memoria y limita el paralelismo de propósito general @smilkov2019.

WebGPU y su lenguaje de *shaders* WGSL surgen precisamente para resolver esa brecha @webgpu @wgsl. Al ofrecer *compute shaders* nativos, manejo explícito de *storage* y *uniform buffers*, y memoria compartida a nivel de *workgroup*, WebGPU acerca la programación GPGPU del navegador a estándares modernos como Direct3D 12, Vulkan o Metal. Hoy en día, herramientas de alto nivel como TensorFlow.js @smilkov2019 o motores de inferencia local en el navegador como WebLLM @ruan2024 ya aprovechan este estándar. No obstante, usar librerías de alto nivel introduce capas de abstracción y gestión automática de tensores cuyo costo real conviene contrastar contra una implementación nativa escrita desde cero.

El problema que abordamos en este trabajo es evaluar de forma justa qué tan eficiente resulta implementar un algoritmo fundamental de optimización —la regresión lineal vectorizada mediante descenso de gradiente— directamente en WebGPU y WGSL puro, frente a soluciones establecidas como TensorFlow.js (en WebGPU y WebGL) y los *baselines* tradicionales de Python (NumPy y TensorFlow en CPU). Más allá de medir el tiempo por época, nos interesa responder si la aceleración en una GPU integrada de consumo cotidiano logra compensar el costo de transferir los datos desde la CPU @gregg2011 y compilar los *shaders*, y en qué tamaño de problema aparece ese punto de quiebre (*break-even*).

Las principales contribuciones de este artículo son las siguientes:
- Implementamos un *pipeline* ligero en JavaScript puro y *compute shaders* en WGSL para entrenar regresión lineal vectorizada sin librerías externas de aprendizaje automático, incluyendo reducciones paralelas en memoria de *workgroup*.
- Analizamos el impacto de la disposición de memoria comparando el acceso por filas frente a una matriz transpuesta, respaldado por un análisis de intensidad operacional bajo el modelo Roofline @williams2009.
- Documentamos un protocolo reproducible de sincronización por bloques de 20 épocas que evita bloqueos del controlador (`DXGI_ERROR_DEVICE_HUNG`) en cargas grandes y amortiza la latencia de espera entre CPU y GPU.
- Presentamos una comparativa empírica controlada en `fp32` entre WebGPU nativo, TensorFlow.js y Python sobre conjuntos sintéticos escalables y el dataset real California Housing @pace1997.

El resto del artículo se organiza de la siguiente manera: en la @sec:rel revisamos el trabajo relacionado; en la @sec:arq detallamos la formulación matemática y el diseño de los *shaders* en WGSL; en la @sec:exp describimos el entorno experimental, el protocolo de medición y los resultados obtenidos; en la @sec:disc discutimos los hallazgos y limitaciones; y en la @sec:conc cerramos con las conclusiones y líneas de trabajo futuro.

= Trabajo relacionado <sec:rel>

El cómputo numérico y el aprendizaje automático en el navegador han evolucionado rápido gracias a librerías que abstraen el hardware gráfico. TensorFlow.js @smilkov2019 popularizó el entrenamiento y la inferencia en JavaScript mediante un *backend* en WebGL y, más recientemente, incorporó soporte para WebGPU para reducir la sobrecarga de llamadas y aprovechar *compute shaders*. Un estudio empírico evaluó qué tan lejos puede llegar la ejecución de redes profundas directamente en el navegador @ma2019, y propuestas recientes como WebLLM @ruan2024 demuestran que es posible ejecutar modelos complejos de forma local usando WebGPU como acelerador, de forma análoga a como PyTorch @paszke2019 o TensorFlow @abadi2016 dominan el ecosistema en Python.

Sin embargo, la mayoría de estas herramientas están diseñadas como *frameworks* generales para grafos complejos o inferencia de redes profundas. En algoritmos iterativos relativamente simples y con baja intensidad aritmética, como la regresión lineal por lotes completos, el costo de orquestación del *framework* puede pesar tanto como el cálculo mismo. Por otro lado, los fundamentos clásicos de cómputo en GPU @owens2008, las reducciones paralelas en memoria compartida descritas en @harris2007, las comparativas objetivas entre CPU y GPU @lee2010 @gregg2011 y el análisis de cuellos de botella de memoria del modelo Roofline @williams2009 siguen siendo la base para exprimir el rendimiento de *kernels* escritos a mano. Nuestro trabajo retoma esos principios clásicos de programación paralela y los aplica al estándar actual de WebGPU @wgsl para medir de forma transparente dónde están las ganancias reales y los límites prácticos frente a los *frameworks* ya consolidados.

= Arquitectura de la regresión lineal vectorizada en WebGPU <sec:arq>

== Formulación matemática <sec:mat>

Partimos de una matriz de datos $X in RR^(N times D)$ con $N$ instancias y $D$ características, junto con un vector objetivo $y in RR^N$. Para no tratar el sesgo $b$ por separado, lo absorbemos agregando una columna de unos a $X$, de modo que $tilde(X) = [X, bold(1)] in RR^(N times (D+1))$, y agrupamos todos los parámetros en $theta = [w; b] in RR^(D+1)$. Con esto, la predicción del modelo queda como $hat(y) = tilde(X) theta$ y la función de costo que buscamos minimizar es:

$ J(theta) = 1/(2N) norm(tilde(X) theta - y)^2 . $ <eq:costo>

Su gradiente es $nabla J(theta) = 1/N tilde(X)^T (tilde(X) theta - y)$, así que en cada época del descenso de gradiente por lotes completos actualizamos los parámetros con:

$ theta := theta - alpha/N tilde(X)^T (tilde(X) theta - y), $ <eq:gd>

donde $alpha$ es la tasa de aprendizaje (equivalente al factor $alpha slash m$ del planteamiento, tomando $m = N$). Esta variante clásica de descenso de gradiente por lotes completos es la descrita en @ruder2016. En la práctica, cada época se divide en tres pasos bien claros: (i) calcular el residual $e = tilde(X) theta - y in RR^N$; (ii) obtener el gradiente $g = 1/N tilde(X)^T e in RR^(D+1)$; y (iii) actualizar $theta := theta - alpha g$.

Para medir qué tan bien converge el modelo usamos dos métricas estándar: el error cuadrático medio, $"MSE" = 1/N norm(e)^2 = 2 J(theta)$, y el coeficiente de determinación, $R^2 = 1 - "SSE" slash "SST"$, donde $"SSE" = norm(e)^2$ y $"SST" = norm(y - overline(y))^2$.

*Intensidad operacional.* Cada elemento de $X$ interviene en dos productos matriz-vector por época (uno para el residual y otro para el gradiente). Esto representa 4 operaciones de punto flotante por cada 8 bytes leídos en `fp32`, lo que da una intensidad operacional de apenas $approx 0.5$ FLOP/byte y un tráfico de memoria de al menos $8 N D$ bytes por época (en nuestros *kernels* es algo mayor, porque `gradient` relee $e$ en cada *workgroup*). De acuerdo con el modelo Roofline @williams2009, un *kernel* con una intensidad tan baja queda, en principio, limitado por el sistema de memoria y no por la capacidad de cómputo; en la @sec:disc contrastamos esta expectativa con el ancho de banda efectivo que medimos.

== Diseño de los compute shaders en WGSL <sec:wgsl>

*Buffers.* Desde JavaScript (el anfitrión) creamos seis recursos agrupados en un solo _bind group_: un _uniform buffer_ de 16 bytes con los parámetros $(N, D, alpha)$ y cinco _storage buffers_: $X$ y $y$ de solo lectura, más $theta$, $e$ y $g$ de lectura y escritura, todo definido en WGSL @wgsl. Los datos se suben a la GPU una única vez al inicio usando `queue.writeBuffer`; durante el entrenamiento no hay transferencias entre CPU y GPU, salvo cuando leemos métricas fuera de cronómetro.

*Kernels y workgroups.* Cada época dispara tres kernels en secuencia (@tab:kernels).

#figure(
  table(
    columns: (auto, auto, auto, 1fr),
    align: (left, left, left, left),
    [*Kernel*], [*Workgroups*], [*Hilos/WG*], [*Trabajo*],
    [`residual`], [$ceil(N / 256)$], [256], [Un hilo por fila: $e_i = b + sum_j X_(i j) w_j - y_i$],
    [`gradient`], [$D + 1$], [256], [Un workgroup por parámetro (el último es el sesgo); reducción en memoria compartida],
    [`update`], [$ceil((D + 1) / 128)$], [128], [Un hilo por parámetro: $theta_j := theta_j - alpha g_j$],
  ),
  caption: [Kernels WGSL, configuración de despacho y trabajo por hilo.],
) <tab:kernels>

*Reducción en memoria compartida.* En `gradient`, cada uno de los 256 hilos de un workgroup recorre las $N$ filas con saltos de 256 para acumular una suma parcial y la guarda en memoria compartida (`var<workgroup>`, usando 1 KiB de los 32 KiB disponibles en el adaptador). Luego aplicamos una reducción en árbol con direccionamiento secuencial, siguiendo la estrategia de @harris2007, para sumar las 256 parciales en 8 pasos sincronizados con `workgroupBarrier()`; al final, el hilo 0 escribe $g_j$.

```wgsl
var<workgroup> scratch: array<f32, 256>;

@compute @workgroup_size(256)
fn gradient(@builtin(workgroup_id) wid: vec3<u32>,
            @builtin(local_invocation_id) lid: vec3<u32>) {
  let j = wid.x;                        // parámetro j (j = D: sesgo)
  var acc = 0.0;
  var i = lid.x;
  while (i < P.n) {                     // suma parcial con paso 256
    var xv = 1.0;
    if (j < P.d) { xv = X[j * P.n + i]; }
    acc += xv * err[i];
    i += 256u;
  }
  scratch[lid.x] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { // reducción en árbol
    if (lid.x < s) { scratch[lid.x] += scratch[lid.x + s]; }
    workgroupBarrier();
  }
  if (lid.x == 0u) { grad[j] = scratch[0] / f32(P.n); }
}
```

*Disposición de $X$ en memoria.* Probamos dos formas de acomodar $X$. En la variante por _filas_, $X$ se almacena como $X[i dot D + j]$, lo que hace que hilos vecinos dentro de un _warp_ lean direcciones separadas por $D$ elementos. En la variante _transpuesta_, guardamos $X$ como una matriz $D times N$ ($X[j dot N + i]$), logrando que hilos consecutivos lean posiciones contiguas en memoria. La transposición se hace en CPU antes de subir los datos y su tiempo se suma al costo de transferencia.

*Control del bucle.* Cada época consiste en tres _dispatches_ dentro de un mismo _compute pass_, garantizando que cada kernel vea lo que escribió el anterior @webgpu. Desde el anfitrión podemos esperar a la GPU con `onSubmittedWorkDone()` al final de cada época o hacerlo por bloques (@sec:protocolo). Al principio intentamos enviar las 200 épocas juntas en un solo `submit`, pero para $N = 10^5$ y $D = 50$ el dispositivo se colgó con el error `DXGI_ERROR_DEVICE_HUNG`. Lo más probable es que se deba al límite de tiempo que impone Windows a un trabajo continuo en GPU (hipótesis no verificada), así que optamos por sincronizar en bloques de 20 épocas.

= Configuración experimental y evaluación <sec:exp>

== Entorno de hardware y software

Todas las pruebas se corrieron en la misma máquina física, cuyas especificaciones se resumen en la @tab:hw.

#figure(
  table(
    columns: (auto, 1fr),
    align: (left, left),
    [*Componente*], [*Descripción*],
    [CPU], [Intel Core i7-6600U, 2 núcleos y 4 hilos, 2.60 GHz nominales],
    [Memoria], [16 GB de RAM, compartida con la GPU integrada],
    [GPU], [Intel HD Graphics 520 (integrada, Gen 9), controlador 31.0.101.2111],
    [Sistema operativo], [Windows 10 (compilación 19045)],
    [Navegador], [Microsoft Edge 158.0.4370.61, WebGPU sobre Direct3D 12],
    [Límites WebGPU], [Storage buffer de hasta 2 GiB, 1024 invocaciones por workgroup, 32 KiB de memoria de workgroup],
    [Python], [3.12.7; NumPy 2.5.5 @harris2020numpy; TensorFlow 2.22.0 @abadi2016 (solo CPU en Windows nativo)],
    [TensorFlow.js], [4.22.0 @smilkov2019, backends WebGPU y WebGL],
  ),
  caption: [Entorno de las mediciones. Todas las plataformas se ejecutaron en la misma máquina.],
) <tab:hw>

== Datos

Trabajamos con conjuntos de datos sintéticos controlados y un dataset real. Los datos sintéticos siguen el modelo $y = X w + b + epsilon$, con $X_(i j) tilde cal(N)(0, 1)$, ruido $epsilon tilde cal(N)(0, 0.1^2)$, sesgo $b = 3$ y semilla fija (42) en `fp32`; por el ruido agregado, el MSE mínimo esperado ronda $approx 0.01$. Para probar la escalabilidad en filas fijamos $D = 10$ y variamos $N in \{10^3, 10^4, 10^5, 10^6\}$; para probar el efecto de las características fijamos $N = 10^5$ y variamos $D in \{2, 10, 50, 100\}$.

Como caso real usamos California Housing ($N = 20 thin 640$, $D = 8$) @pace1997, cargado desde scikit-learn @pedregosa2011 y estandarizado (media 0 y desviación 1) tanto en $X$ como en $y$; su solución exacta por mínimos cuadrados tiene un MSE de $0.3938$ ($R^2 approx 0.606$). Todos los datasets se exportaron una sola vez en formato binario `fp32` para que las tres plataformas leyeran exactamente los mismos archivos.

== Protocolo de medición <sec:protocolo>

Para que la comparación fuera justa, todas las implementaciones usaron `fp32`, arrancaron en $theta^((0)) = 0$, con $alpha = 0.1$, 200 épocas y descenso de gradiente por lotes completos sobre los mismos datos. Comparamos NumPy y TensorFlow en CPU (_baselines_ de Python), TensorFlow.js con WebGPU y WebGL, y nuestras dos variantes en WebGPU nativo.

Evaluamos dos formas de sincronizar: (a) _una espera por época_ (`.numpy()` en TensorFlow, `await data()` en TF.js y `onSubmittedWorkDone()` en WebGPU); y (b) _por lotes_, esperando una vez cada 20 épocas para amortizar la latencia de sincronización, que tomamos como protocolo principal. Cada configuración se repitió 5 veces para reportar la mediana y la desviación estándar poblacional del tiempo por época (calculado dividiendo el bloque completo entre 200), descartando un calentamiento previo. También registramos el tiempo de la primera época (_warm-up_, que incluye el trazado de `tf.function` en TensorFlow o la compilación de shaders en TF.js y WebGPU), el tiempo de transferencia al dispositivo con sincronización, y la compilación de shaders en WebGPU medida una vez por página. La curva de convergencia se midió en una corrida aparte sin cronómetro, evaluando el MSE antes de cada actualización.

== Métricas <sec:metricas>

Definimos la aceleración (_speedup_) como $S = T_"ref" slash T_"webgpu"$, de modo que $S > 1$ significa que nuestra implementación en WebGPU fue más rápida. Además del tiempo por época, reportamos el tiempo total de las 200 épocas como $T_"total" = T_"transf" + T_"warm-up" + 200 dot T_"época"$ (sumando $T_"compilación"$ en WebGPU). Finalmente, estimamos el punto de quiebre (_break-even_) —el tamaño de $N$ o $D$ donde $S$ cruza el valor 1— mediante interpolación en escala log-log entre puntos medidos, aceptándolo solo si $S > 1.2$ en algún punto del rango para evitar falsos cruces por ruido de medición.

== Resultados experimentales <sec:res>

=== Rendimiento por época y escalabilidad

En la @tab:res_sinteticos resumimos la mediana del tiempo por época bajo el protocolo principal por bloques de 20 épocas (junto con su desviación estándar sobre 5 repeticiones) para los siete escenarios sintéticos. Los datos muestran dos comportamientos bien marcados según si comparamos dentro del navegador o frente al entorno nativo en Python.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    [*Configuración*], [*WebGPU trans.*], [*WebGPU filas*], [*TF.js WebGPU*], [*TF.js WebGL*], [*NumPy CPU*], [*TF CPU*],
    [$N=10^3, D=10$], [$0.175 plus.minus 0.018$], [$0.188 plus.minus 0.005$], [$1.461 plus.minus 0.064$], [$1.954 plus.minus 0.078$], [$0.062 plus.minus 0.019$], [$0.123 plus.minus 0.002$],
    [$N=10^4, D=10$], [$0.390 plus.minus 0.009$], [$0.410 plus.minus 0.017$], [$1.767 plus.minus 0.108$], [$2.635 plus.minus 0.033$], [$0.175 plus.minus 0.008$], [$0.430 plus.minus 0.005$],
    [$N=10^5, D=10$], [$1.907 plus.minus 0.174$], [$1.992 plus.minus 0.160$], [$9.337 plus.minus 0.179$], [$7.244 plus.minus 0.144$], [$1.492 plus.minus 0.028$], [$1.133 plus.minus 0.005$],
    [$N=10^6, D=10$], [$21.027 plus.minus 0.027$], [$19.871 plus.minus 0.174$], [$87.792 plus.minus 0.393$], [$86.403 plus.minus 0.296$], [$16.790 plus.minus 0.146$], [$7.211 plus.minus 0.178$],
    [$N=10^5, D=2$], [$1.050 plus.minus 0.063$], [$1.020 plus.minus 0.056$], [$8.273 plus.minus 0.390$], [$3.049 plus.minus 0.027$], [$0.435 plus.minus 0.058$], [$0.771 plus.minus 0.007$],
    // REVISAR !!! que no se me olvide compararlas contra las del csv
    [$N=10^5, D=50$], [$8.120 plus.minus 0.037$], [$11.102 plus.minus 0.313$], [$20.739 plus.minus 0.299$], [$45.907 plus.minus 0.526$], [$5.688 plus.minus 0.226$], [$2.277 plus.minus 0.226$],
    [$N=10^5, D=100$], [$14.861 plus.minus 0.017$], [$20.911 plus.minus 0.026$], [$38.007 plus.minus 0.160$], [$105.265 plus.minus 0.712$], [$7.637 plus.minus 0.059$], [$4.247 plus.minus 0.016$],
  ),
  caption: [Mediana y desviación estándar del tiempo por época en milisegundos (protocolo por bloques de 20 épocas) sobre conjuntos sintéticos en `fp32`.],
) <tab:res_sinteticos>

Dentro del navegador, nuestra implementación en WebGPU nativo supera de forma consistente a TensorFlow.js en todas las escalas probadas (@fig:escalabilidad). Al variar $N$ con $D = 10$, WebGPU transpuesta tarda entre $0.175$ ms ($N = 10^3$) y $21.027$ ms ($N = 10^6$), mientras que TensorFlow.js WebGPU tarda entre $1.461$ ms y $87.792$ ms, y TensorFlow.js WebGL entre $1.954$ ms y $86.403$ ms. En la carga más grande ($N = 10^6, D = 10$), WebGPU por filas ($19.871$ ms) alcanza una ventaja de $4.42 times$ sobre TF.js WebGPU y $4.35 times$ sobre TF.js WebGL.

Al aumentar la dimensionalidad $D$ con $N = 10^5$, la ventaja de acomodar la matriz transpuesta en memoria se vuelve evidente. Mientras que para $D = 2$ y $D = 10$ las variantes por filas y transpuesta rinden prácticamente igual ($1.020$ ms vs. $1.050$ ms en $D=2$; $1.992$ ms vs. $1.907$ ms en $D=10$), al llegar a $D = 50$ la variante transpuesta baja el tiempo de $11.102$ ms a $8.120$ ms ($1.37 times$ más rápida), y en $D = 100$ pasa de $20.911$ ms a $14.861$ ms ($1.41 times$ más rápida, un ahorro de $28.9%$).

#figure(
  image("fig_tiempos.png", width: 100%),
  caption: [Escalabilidad del tiempo por época en lote (ms, escala logarítmica) al variar el número de instancias $N$ (izquierda) y características $D$ (derecha).],
) <fig:escalabilidad>

=== Caso real: California Housing y consistencia numérica

En el conjunto real California Housing ($N = 20 thin 640, D = 8$), todas las plataformas convergen exactamente al mismo punto en `fp32` tras 200 épocas: $"MSE" = 0.39868$ y $R^2 = 0.60132$ (@tab:res_ch), cerca de la solución analítica exacta ($0.3938$). Como se observa en la @fig:convergencia, las curvas de pérdida de las seis implementaciones se superponen por completo tanto en el conjunto sintético ($N = 10^5, D = 10$, estabilizándose en el piso de ruido $approx 0.01$) como en California Housing. Esto indica que la reducción paralela en memoria de *workgroup* no introduce derivas numéricas apreciables respecto a NumPy o TensorFlow.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    [*Plataforma*], [*Transf. (ms)*], [*Warm-up + Comp. (ms)*], [*Época lote (ms)*], [*$T_"total"$ (ms)*], [*MSE*], [*$R^2$*],
    [NumPy CPU], [$0.00$], [$0.00$], [$0.223$], [$44.63$], [$0.39868$], [$0.60132$],
    [WebGPU transpuesta], [$6.30$], [$11.40$], [$0.519$], [$121.40$], [$0.39868$], [$0.60132$],
    [WebGPU filas], [$3.70$], [$17.00$], [$0.518$], [$124.30$], [$0.39868$], [$0.60132$],
    [TensorFlow CPU], [$1.38$], [$49.50$], [$0.465$], [$143.93$], [$0.39868$], [$0.60132$],
    
    [TF.js WebGPU], [$9.00$], [$9.00$], [$2.485$], [$514.90$], [$0.39868$], [$0.60132$],
    [TF.js WebGL], [$36.20$], [$130.80$], [$3.101$], [$787.10$], [$0.39868$], [$0.60132$],
  ),
  caption: [Resultados completos en California Housing ($N = 20 thin 640, D = 8$) en `fp32`. En WebGPU, la columna de inicialización suma *warm-up* y compilación.],
) <tab:res_ch>

#figure(
  image("fig_convergencia.png", width: 100%),
  caption: [Curvas de convergencia del MSE en `fp32` para el conjunto sintético $N = 10^5, D = 10$ (izquierda) y California Housing (derecha). Todas las implementaciones siguen exactamente la misma trayectoria.],
) <fig:convergencia>

Al incluir los costos fijos de inicio en $T_"total"$, WebGPU transpuesta ($121.40$ ms) y WebGPU filas ($124.30$ ms) resultan más rápidas que TensorFlow CPU ($143.93$ ms), aunque su tiempo por época es ligeramente mayor ($0.519$ ms contra $0.465$ ms): el *warm-up* de TensorFlow en CPU toma $49.50$ ms, frente a $11.40$ ms de compilación y *warm-up* en WebGPU transpuesta. Este resultado depende de la caché de *shaders* del controlador (compilación de $approx 5$–$10$ ms): en la primera carga de una página, o tras modificar el *shader*, observamos $164$–$172$ ms, lo que elevaría el total de WebGPU a $approx 280$ ms y anularía la ventaja sobre TensorFlow CPU. Además, WebGPU nativo es $4.24 times$ más rápido en tiempo total que TF.js WebGPU ($514.90$ ms) y $6.48 times$ más rápido que TF.js WebGL ($787.10$ ms).

=== Aceleración (speedup), tiempo total y punto de quiebre

La @tab:speedup y la @fig:speedup resumen el *speedup* $S = T_"ref" slash T_"WebGPU"$ obtenido por época en lote. Frente a TensorFlow.js, WebGPU nativo (transpuesta) logra aceleraciones de entre $2.55 times$ y $8.37 times$ sobre el *backend* WebGPU, y de entre $2.90 times$ y $11.19 times$ sobre WebGL, superando el umbral $S > 1.0$ en todo el rango medido (sin requerir punto de quiebre intermedio porque ya parte por encima de $1.0$).

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, right, right, right, left),
    [*Referencia ($T_"ref"$)*], [*Mín. $S$*], [*Máx. $S$*], [*$S$ en $N=10^5, D=100$*], [*Break-even ($S > 1.2$)*],
    [TensorFlow.js WebGL], [$2.90 times$], [$11.19 times$], [$7.08 times$], [$S > 1.2$ en todo el rango],
    [TensorFlow.js WebGPU], [$2.55 times$], [$8.37 times$], [$2.56 times$], [$S > 1.2$ en todo el rango],
    [WebGPU filas], [$0.95 times$], [$1.41 times$], [$1.41 times$], [Supera $1.2 times$ desde $D = 50$ ($1.37 times$)],
    [TensorFlow CPU], [$0.28 times$], [$1.10 times$], [$0.29 times$], [No alcanzado (máx. $1.10 times$ en $N=10^4$)],
    [NumPy CPU], [$0.35 times$], [$0.80 times$], [$0.51 times$], [No alcanzado (máx. $0.80 times$ en $N=10^6$)],
  ),
  caption: [Resumen de aceleración $S$ de WebGPU transpuesta frente a cada plataforma de referencia (tiempo por época en lote). En la fila «WebGPU filas», $S = T_"filas" slash T_"transpuesta"$.],
) <tab:speedup>

En cambio, frente a las implementaciones nativas en CPU sobre esta máquina, **no se alcanzó el punto de quiebre** bajo nuestro criterio ($S > 1.2$): contra NumPy CPU el máximo fue $S = 0.80 times$ ($N = 10^6, D = 10$; $0.84 times$ usando WebGPU filas) y contra TensorFlow CPU alcanzó $1.10 times$ apenas en $N = 10^4, D = 10$ antes de caer a $0.28 times$–$0.34 times$ en los tamaños mayores.

#figure(
  image("fig_speedup.png", width: 100%),
  caption: [Aceleración $S$ (escala logarítmica) de WebGPU filas (arriba) y WebGPU transpuesta (abajo) frente a las plataformas de referencia, mostrando la línea de *break-even* ($S = 1.0$).],
) <fig:speedup>

Finalmente, la @fig:ttotal desglosa el tiempo total acumulado $T_"total"$ para la carga más exigente en dimensionalidad ($N = 10^5, D = 100$). Aquí se observa que el cómputo de las 200 épocas representa entre el $92.1%$ y el $97.7%$ del tiempo total en las implementaciones GPU del navegador, mientras que la transferencia de datos (incluyendo la transposición en CPU) pasa de $123.3$ ms en WebGPU filas a $218.3$ ms en WebGPU transpuesta. A pesar de esos $95$ ms extra al inicio, la ganancia de $6.05$ ms por época hace que el tiempo total baje de $4 thin 352.1$ ms a $3 thin 225.5$ ms (un ahorro neto del $25.9%$).

#figure(
  image("fig3_desglose_t_total.png", width: 100%),
  caption: [Desglose del tiempo total $T_"total"$ para 200 épocas en $N = 100 thin 000, D = 100$.],
) <fig:ttotal>

= Discusión <sec:disc>

Los resultados obtenidos en la @sec:res nos permiten analizar qué pasa realmente cuando llevamos un algoritmo iterativo sencillo a WebGPU sobre hardware integrado.

*Intensidad operacional y efecto de la transposición.* Como anticipamos en la @sec:mat mediante el modelo Roofline @williams2009, cada época de descenso de gradiente apenas realiza $approx 0.5$ FLOP por byte leído, por lo que cabe esperar que el tiempo se dedique más a acceder a la memoria que a multiplicar. En ese escenario, la forma en que acomodamos la matriz $X$ resulta determinante cuando crece $D$: en $N = 10^5, D = 50$, la variante transpuesta reduce el tiempo por época de $11.102$ ms a $8.120$ ms ($1.37 times$ más rápida), y en $D = 100$ baja de $20.911$ ms a $14.861$ ms ($1.41 times$ más rápida). Aunque transponer en CPU eleva la transferencia inicial de $123.3$ ms a $218.3$ ms en $D = 100$, ese costo extra se amortiza sobradamente a lo largo de las 200 épocas, reduciendo el tiempo total $T_"total"$ en un $25.9%$ ($3 thin 225.5$ ms frente a $4 thin 352.1$ ms). En cambio, cuando $D = 10$ y $N = 10^6$, el acceso por filas resulta ligeramente más veloz ($19.871$ ms vs. $21.027$ ms). Como el tiempo por época no incluye la transferencia, la causa debe estar en el patrón de acceso: con pocas columnas, cada fila ocupa pocos bytes contiguos y la lectura con salto $D$ penaliza menos. No verificamos esta explicación.

*Aceleración (speedup) y ancho de banda efectivo.* En un sistema con GPU integrada (Intel HD Graphics 520, @tab:hw), CPU y GPU comparten los mismos 16 GB de RAM física, de modo que desaparece la transferencia a través de un bus entre dispositivos, uno de los costos que más distorsionan las comparaciones CPU-GPU @gregg2011. Aun así, WebGPU no supera a NumPy ($S$ entre $0.33 times$ y $0.84 times$ según la variante) ni a TensorFlow CPU en las cargas grandes (entre $0.20 times$ y $0.36 times$ en $N = 10^6, D = 10$ y en $N = 10^5, D = 100$). Para cuantificarlo estimamos el ancho de banda efectivo como $8 N D slash T_"época"$ (cota inferior del tráfico: $X$ se lee dos veces por época). Con $N D = 10^7$, TensorFlow en CPU alcanza $approx 11.1$ GB/s ($N = 10^6, D = 10$) y $approx 18.8$ GB/s ($N = 10^5, D = 100$), NumPy $approx 4.8$ y $approx 10.5$ GB/s, mientras que WebGPU por filas y transpuesta llegan a $approx 4.0$ y $3.8$ GB/s en el primer caso y a $approx 3.8$ y $5.4$ GB/s en el segundo. Como la CPU extrae de la misma RAM un ancho de banda mayor, la brecha no puede atribuirse únicamente a que ambas compartan la memoria; es más probable que nuestros *kernels* no saturen el sistema de memoria (accesos poco coalescidos, solo $D + 1$ *workgroups* en `gradient` y relectura de $e$ en cada *workgroup*), hipótesis que dejamos para trabajo futuro. Este resultado es coherente con @lee2010, quienes encontraron que, tras optimizar el código para ambas plataformas, la ventaja de una GPU sobre una CPU se reduce a unas $2.5 times$ en promedio; nuestra GPU integrada es, además, mucho más modesta que la GTX 280 de ese estudio. Dentro del navegador, en cambio, WebGPU nativo supera con holgura a TensorFlow.js (entre $2.55 times$ y $8.37 times$ frente a su *backend* WebGPU y hasta $11.19 times$ frente a WebGL), probablemente por eliminar la sobrecarga de despacho y de gestión de tensores del *framework*.

*Costo de transferencia, warm-up y punto de quiebre.* Al observar el tiempo total $T_"total"$ (@sec:metricas), queda claro que el tiempo por época no cuenta toda la historia en conjuntos medianos y pequeños @gregg2011. Para $N = 10^3, D = 10$, WebGPU transpuesta tarda $53.90$ ms en total ($34.90$ ms de cómputo más $19.00$ ms entre transferencia, *warm-up* y compilación), frente a apenas $12.31$ ms de NumPy CPU. En California Housing, la ventaja de WebGPU sobre TensorFlow CPU en $T_"total"$ ($121.40$ ms vs. $143.93$ ms) no proviene del cómputo ($0.519$ ms vs. $0.465$ ms por época) sino del trazado inicial de `tf.function`, y depende de la caché de *shaders* (@sec:res). Respecto al punto de quiebre (*break-even*), frente a TensorFlow.js se cumple $S > 1.2$ desde la escala más pequeña ($N = 10^3$), mientras que frente a NumPy y TensorFlow CPU no se alcanza en el rango evaluado. En $N = 10^5, D = 100$, el cómputo domina entre el $92.1%$ y el $97.7%$ de $T_"total"$ en GPU, reduciendo el peso relativo de la transferencia inicial.

*Limitaciones detectadas en WebGPU.* Más allá del rendimiento bruto, nos topamos con restricciones prácticas del estándar y de los controladores actuales. El caso más claro fue la pérdida del dispositivo (`DXGI_ERROR_DEVICE_HUNG`) al encolar las 200 épocas en un solo `submit` para $N = 10^5$ y $D = 50$. Aunque sincronizar en bloques de 20 épocas resolvió el problema y permitió amortizar la latencia de `onSubmittedWorkDone()` (bajando, por ejemplo, de $3.514$ ms por época individual a $0.519$ ms por época en lote en California Housing, una mejora de $6.8 times$), esto sugiere que el navegador y el sistema operativo (TDR en Windows sobre Direct3D 12) imponen límites estrictos de tiempo por envío. Asimismo, la precisión en `fp32` resultó consistente entre plataformas (alcanzando $"MSE" = 0.39868$ y $R^2 = 0.60132$ en California Housing en todas ellas), pero la ausencia de un tipo `f64` en WGSL @wgsl limita su uso directo si se requiriera mayor precisión numérica sin reescalar los datos.

= Conclusiones y trabajo futuro <sec:conc>

En este trabajo diseñamos, implementamos y evaluamos un *pipeline* de regresión lineal vectorizada en WebGPU y WGSL puro, comparándolo bajo un protocolo controlado en `fp32` frente a TensorFlow.js (WebGPU/WebGL) y Python (NumPy y TensorFlow en CPU).

A partir de la evidencia experimental podemos concluir que:
- Es completamente viable construir algoritmos de optimización numérica en el navegador sin librerías externas de aprendizaje automático, manteniendo exactamente la misma convergencia en MSE y $R^2$ que los *frameworks* de referencia ($"MSE" = 0.39868, R^2 = 0.60132$ en California Housing).
- Dentro del navegador, escribir *compute shaders* nativos en WGSL ofrece una ganancia sustancial frente a soluciones de alto nivel, logrando entre $2.55 times$ y $8.37 times$ de aceleración sobre TensorFlow.js WebGPU y hasta $11.19 times$ sobre WebGL. Sin embargo, en una laptop con GPU integrada (Intel HD Graphics 520) que comparte la RAM con el procesador, el cómputo nativo en CPU (NumPy y TensorFlow) fue igual o más rápido en todos los tamaños probados (salvo una paridad con TensorFlow en $N = 10^4$) y no se alcanza un punto de quiebre (*break-even*) a favor de WebGPU. El ancho de banda efectivo de nuestros *kernels* ($approx 4$–$5$ GB/s) es menor que el de TensorFlow en CPU ($approx 11$–$19$ GB/s), por lo que queda margen de optimización.
- En algoritmos de baja intensidad aritmética ($approx 0.5$ FLOP/byte), donde el acceso a memoria domina, optimizar la localidad de acceso (mediante la matriz transpuesta, que mejora hasta $1.41 times$ en $D = 100$) y agrupar los envíos en bloques de 20 épocas es tan importante como el diseño del *kernel* mismo, tanto para reducir el tiempo por época como para evitar bloqueos del controlador (`DXGI_ERROR_DEVICE_HUNG`).

Como líneas de trabajo futuro, planeamos extender estos *compute shaders* a algoritmos con mayor intensidad aritmética —como descenso de gradiente por mini-lotes (*mini-batch*), regresión logística con función sigmoide y redes neuronales multicapa—, donde la reutilización de datos en memoria compartida de *workgroup* pueda aprovechar mejor el cómputo paralelo. También queda pendiente replicar este mismo *benchmark* en GPUs dedicadas con memoria VRAM independiente para observar cómo se desplaza el punto de quiebre frente a una GPU integrada, y reducir la relectura de $e$ en `gradient` para acercar el ancho de banda efectivo al de la CPU.