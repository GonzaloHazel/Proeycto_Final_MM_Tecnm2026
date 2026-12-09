"""Prepara California Housing (dataset real) en el mismo formato binario fp32.

Estandariza X e y (media 0, desviación 1) y guarda datos/real_N{N}_D{D}_*.
Ejecutar desde la raíz del proyecto:  python datos_reales.py
"""
import json, os
import numpy as np
from sklearn.datasets import fetch_california_housing

os.makedirs("datos", exist_ok=True)
d = fetch_california_housing()

# Estandarizar en float64 y luego pasar a float32
X = d.data.astype(np.float64)
y = d.target.astype(np.float64)
X = (X - X.mean(axis=0)) / X.std(axis=0)
y = (y - y.mean()) / y.std()
X, y = X.astype(np.float32), y.astype(np.float32)
N, D = X.shape

# Referencia: MSE de la solución exacta (mínimos cuadrados con sesgo)
Xa = np.hstack([X, np.ones((N, 1), dtype=np.float32)])
theta = np.linalg.lstsq(Xa, y, rcond=None)[0]
mse_exacto = float(np.mean((Xa @ theta - y) ** 2))

pre = f"datos/real_N{N}_D{D}"
X.tofile(pre + "_X.bin")
y.tofile(pre + "_y.bin")
with open(pre + "_meta.json", "w") as f:
    json.dump({"N": N, "D": D, "dtype": "float32", "origen": "California Housing",
               "caracteristicas": list(d.feature_names), "mse_exacto": mse_exacto}, f)
print(f"Listo: N={N:,} D={D}  MSE exacto={mse_exacto:.6f}")