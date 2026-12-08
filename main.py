"""Benchmark de regresión lineal por descenso de gradiente (baseline de Python).

Genera los datasets sintéticos (fp32, semilla fija), entrena con NumPy y con
TensorFlow (CPU, y GPU si existe) y guarda resultados_<maquina>.csv + una gráfica.
Ejecutar desde la carpeta raíz del proyecto:  python python/benchmark.py
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # menos ruido de TensorFlow

import json, time, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Configuración común (debe coincidir con el HTML de WebGPU)
# ------------------------------------------------------------
SEED = 42
ALPHA = 0.1
EPOCHS = 200
CARPETA_DATOS = "datos"
MAQUINA = "Laptop i7-6600U"   # cambia a "Colab T4" si corres en Colab
REPS = 5                      # repeticiones por configuración
LOTE = 20     # épocas por llamada en el protocolo por lotes (igual que en WebGPU y TF.js)

# Barrido de N (con D=10) y barrido de D (con N=100,000)
configs = {(n, 10) for n in [10**3, 10**4, 10**5, 10**6]}
configs |= {(10**5, d) for d in [2, 10, 50, 100]}

resultados = []


# ------------------------------------------------------------
# Datos
# ------------------------------------------------------------
def generar_dataset(N, D, seed=SEED):
    """Genera un dataset sintético y lo guarda en disco (float32).

    Modelo: y = X @ w_true + b_true + ruido, con X ~ N(0, 1) y ruido ~ N(0, 0.1²).
    El MSE mínimo esperado es ≈ 0.01.

    Guarda en CARPETA_DATOS: sint_N{N}_D{D}_X.bin, _y.bin y _meta.json.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, D), dtype=np.float32)
    w_true = rng.standard_normal(D, dtype=np.float32)
    b_true = np.float32(3.0)
    ruido = 0.1 * rng.standard_normal(N, dtype=np.float32)
    y = (X @ w_true + b_true + ruido).astype(np.float32)

    prefijo = f"{CARPETA_DATOS}/sint_N{N}_D{D}"
    X.tofile(prefijo + "_X.bin")
    y.tofile(prefijo + "_y.bin")
    with open(prefijo + "_meta.json", "w") as f:
        json.dump({"N": N, "D": D, "dtype": "float32", "seed": seed,
                   "b_true": float(b_true), "w_true": w_true.tolist()}, f)
    print(f"Datos: N={N:>8,}  D={D:>3}  ({X.nbytes/1e6:.1f} MB)")


def cargar_dataset(prefijo):
    """Lee un dataset guardado en binario fp32.

    Returns:
        X (ndarray (N, D)), y (ndarray (N,)), meta (dict).
    """
    meta = json.load(open(prefijo + "_meta.json"))
    N, D = meta["N"], meta["D"]
    X = np.fromfile(prefijo + "_X.bin", dtype=np.float32).reshape(N, D)
    y = np.fromfile(prefijo + "_y.bin", dtype=np.float32)
    return X, y, meta


# ------------------------------------------------------------
# Métricas y entrenamiento
# ------------------------------------------------------------
def calcular_metricas(X, y, w, b):
    """Calcula (MSE, R²) del modelo y_pred = X @ w + b."""
    pred = X @ w + b
    mse = float(np.mean((pred - y) ** 2))
    r2 = float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
    return mse, r2


def entrenar_numpy(X, y, alpha=ALPHA, epochs=EPOCHS):
    """Descenso de gradiente vectorizado (sin ciclos for) con NumPy.

    theta := theta - (alpha/m) * X^T (X theta - y), con b aparte. Parte de ceros.

    Returns:
        w, b, ms_por_epoca (tiempo del bloque completo / epochs).
    """
    m, n = X.shape
    w = np.zeros(n, dtype=np.float32)
    b = np.float32(0.0)
    t0 = time.perf_counter()
    for _ in range(epochs):
        err = X @ w + b - y
        w = w - alpha * (X.T @ err) / m
        b = b - alpha * err.mean()
    ms = (time.perf_counter() - t0) * 1000 / epochs
    return w, b, ms


def entrenar_tensorflow(X_np, y_np, device, alpha=ALPHA, epochs=EPOCHS, lote=LOTE):
    """Misma regresión lineal con TensorFlow, midiendo cada fase.

    Args:
        X_np, y_np (ndarray): datos float32 en CPU.
        device (str): "/CPU:0" o "/GPU:0".

    Returns:
        dict con transfer_ms, warmup_ms (primer paso, incluye el trazado de
        tf.function), ms_epoca (bloque completo / epochs), mse y r2.
    """
    import tensorflow as tf
    N, D = X_np.shape
    with tf.device(device):
        t0 = time.perf_counter()
        X = tf.constant(X_np)
        y = tf.constant(y_np)
        _ = X[0, 0].numpy()                       # fuerza la sincronización
        transfer_ms = (time.perf_counter() - t0) * 1000

        w = tf.Variable(tf.zeros(D))
        b = tf.Variable(0.0)
        m = tf.constant(float(N))

        @tf.function
        def paso():
            """Una época: calcula el gradiente y actualiza w y b."""
            err = tf.linalg.matvec(X, w) + b - y
            gw = tf.linalg.matvec(X, err, transpose_a=True) / m
            gb = tf.reduce_mean(err)
            w.assign_sub(alpha * gw)
            b.assign_sub(alpha * gb)
            return tf.reduce_mean(err ** 2)

        t0 = time.perf_counter()
        paso().numpy()
        warmup_ms = (time.perf_counter() - t0) * 1000

        w.assign(tf.zeros(D))
        b.assign(0.0)
        t0 = time.perf_counter()
        for _ in range(epochs):
            paso().numpy()                        # espera a que termine cada época
        ms_epoca = (time.perf_counter() - t0) * 1000 / epochs

         # 3b) Por lotes: bloques de `lote` épocas dentro de una sola tf.function
        @tf.function
        def bloque():
            """Ejecuta `lote` épocas sin volver a Python entre una y otra."""
            for _ in tf.range(lote):
                paso()
            return tf.identity(w)

        w.assign(tf.zeros(D))
        b.assign(0.0)
        bloque().numpy()                  # trazado del bloque (descartado)
        w.assign(tf.zeros(D))
        b.assign(0.0)
        t0 = time.perf_counter()
        for _ in range(epochs // lote):
            bloque().numpy()              # una espera por bloque
        ms_lote = (time.perf_counter() - t0) * 1000 / epochs

        pred = tf.linalg.matvec(X, w) + b
        mse = float(tf.reduce_mean((pred - y) ** 2))
        r2 = float(1 - tf.reduce_sum((y - pred) ** 2) /
                   tf.reduce_sum((y - tf.reduce_mean(y)) ** 2))

    return {"transfer_ms": transfer_ms, "warmup_ms": warmup_ms,
            "ms_epoca": ms_epoca,"ms_epoca_lote": ms_lote, "mse": mse, "r2": r2}


def agregar(plataforma, meta, corridas):
    """Guarda la mediana (y la desviación) de varias corridas.

    Args:
        plataforma (str): nombre de la plataforma.
        meta (dict): metadatos del dataset (N, D).
        corridas (list[dict]): resultados de cada repetición.
    """
    ms = [c["ms_epoca"] for c in corridas]
    ml = [c["ms_epoca_lote"] for c in corridas]
    resultados.append({
        "maquina": MAQUINA, "plataforma": plataforma,
        "N": meta["N"], "D": meta["D"],
        "transfer_ms": float(np.median([c["transfer_ms"] for c in corridas])),
        "warmup_ms": float(np.median([c["warmup_ms"] for c in corridas])),
        "ms_epoca": float(np.median(ms)),
        "ms_epoca_std": float(np.std(ms)),
        "ms_epoca_lote": float(np.median(ml)),
        "ms_epoca_lote_std": float(np.std(ml)),
        "mse": corridas[0]["mse"], "r2": corridas[0]["r2"],
    })


# ------------------------------------------------------------
# Gráfica
# ------------------------------------------------------------
def graficar_tiempos(df):
    """Grafica ms por época vs N (D=10) y vs D (N=100,000), una línea por plataforma."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for plat, g in df.groupby("plataforma"):
        por_n = g[g.D == 10].sort_values("N")
        por_d = g[g.N == 100_000].sort_values("D")
        ax1.plot(por_n.N, por_n.ms_epoca, "o-", label=plat)
        ax2.plot(por_d.D, por_d.ms_epoca, "o-", label=plat)

    ax1.set_title("Tiempo por época vs N (D = 10)")
    ax1.set_xlabel("Número de filas (N)")
    ax2.set_title("Tiempo por época vs D (N = 100,000)")
    ax2.set_xlabel("Número de características (D)")
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel("ms por época")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig("tiempo_por_epoca.png", dpi=150)
    plt.show()


# ------------------------------------------------------------
# Programa principal
# ------------------------------------------------------------
if __name__ == "__main__":
    os.makedirs(CARPETA_DATOS, exist_ok=True)
    for N, D in sorted(configs):
        if not os.path.exists(f"{CARPETA_DATOS}/sint_N{N}_D{D}_meta.json"):
            generar_dataset(N, D)

    import tensorflow as tf
    dispositivos = ["/CPU:0"]
    if tf.config.list_physical_devices("GPU"):
        dispositivos.append("/GPU:0")
    print("Dispositivos TF:", dispositivos)

    # Calentamiento global (resultado descartado)
    Xw, yw, _ = cargar_dataset(f"{CARPETA_DATOS}/sint_N1000_D10")
    entrenar_numpy(Xw, yw, epochs=5)
    for dev in dispositivos:
        entrenar_tensorflow(Xw, yw, dev, epochs=5)

    for archivo in sorted(glob.glob(f"{CARPETA_DATOS}/sint_*_meta.json")):
        X, y, meta = cargar_dataset(archivo.replace("_meta.json", ""))

        corridas = []
        for _ in range(REPS):
            w, b, ms = entrenar_numpy(X, y)
            mse, r2 = calcular_metricas(X, y, w, b)
            corridas.append({"transfer_ms": 0.0, "warmup_ms": 0.0,
                             "ms_epoca": ms, "ms_epoca_lote": ms,
                             "mse": mse, "r2": r2})
        agregar("NumPy CPU", meta, corridas)

        for dev in dispositivos:
            corridas = [entrenar_tensorflow(X, y, dev) for _ in range(REPS)]
            agregar(f"TensorFlow {dev[1:4]}", meta, corridas)

        print(f"Listo N={meta['N']:,} D={meta['D']}")

    df = pd.DataFrame(resultados)
    nombre_csv = f"resultados_{MAQUINA.replace(' ', '_')}.csv"
    df.to_csv(nombre_csv, index=False)
    print(df.round(4).to_string(index=False))
    graficar_tiempos(df)