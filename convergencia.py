"""MSE por época (sin cronometrar) de NumPy y TensorFlow.
Ejecutar desde la raíz del proyecto:  python convergencia.py
"""
import glob
import numpy as np
import pandas as pd
from main import cargar_dataset, CARPETA_DATOS, ALPHA, EPOCHS


def convergencia_numpy(X, y, alpha=ALPHA, epochs=EPOCHS):
    """MSE al inicio de cada época (antes de actualizar los parámetros)."""
    m, n = X.shape
    w = np.zeros(n, dtype=np.float32)
    b = np.float32(0.0)
    hist = []
    for _ in range(epochs):
        err = X @ w + b - y
        hist.append(float(np.mean(err ** 2)))
        w = w - alpha * (X.T @ err) / m
        b = b - alpha * err.mean()
    return hist


def convergencia_tensorflow(X_np, y_np, alpha=ALPHA, epochs=EPOCHS):
    """Mismo cálculo con TensorFlow; `paso` devuelve el MSE antes de actualizar."""
    import tensorflow as tf
    N, D = X_np.shape
    X, y = tf.constant(X_np), tf.constant(y_np)
    w, b = tf.Variable(tf.zeros(D)), tf.Variable(0.0)
    m = tf.constant(float(N))

    @tf.function
    def paso():
        err = tf.linalg.matvec(X, w) + b - y
        gw = tf.linalg.matvec(X, err, transpose_a=True) / m
        gb = tf.reduce_mean(err)
        w.assign_sub(alpha * gw)
        b.assign_sub(alpha * gb)
        return tf.reduce_mean(err ** 2)

    return [float(paso().numpy()) for _ in range(epochs)]


if __name__ == "__main__":
    filas = []
    for archivo in sorted(glob.glob(f"{CARPETA_DATOS}/sint_*_meta.json")):
        X, y, meta = cargar_dataset(archivo.replace("_meta.json", ""))
        for plat, hist in [("NumPy CPU", convergencia_numpy(X, y)),
                           ("TensorFlow CPU", convergencia_tensorflow(X, y))]:
            for e, v in enumerate(hist):
                filas.append({"plataforma": plat, "N": meta["N"], "D": meta["D"],
                              "epoca": e + 1, "mse": v})
        print(f"Listo N={meta['N']:,} D={meta['D']}")
    pd.DataFrame(filas).to_csv("convergencia_python.csv", index=False)