"""Une los CSV de las tres plataformas y calcula speedup y punto de quiebre.

Entradas (en la raíz del proyecto):
  resultados_Laptop_i7-6600U.csv   (main.py: NumPy y TensorFlow CPU)
  resultados_webgpu_v3.csv         (index.html)
  resultados_tfjs_v2.csv           (tfjs.html: backends webgpu y webgl)
  convergencia_python.csv, convergencia_webgpu.csv, convergencia_tfjs.csv

Salidas: tabla_tiempos.csv, tabla_speedup.csv, fig_tiempos.png, fig_speedup.png,
fig_convergencia.png y un resumen en consola.
Ejecutar desde la raíz del proyecto:  python analisis.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

EPOCHS = 200
PROPUESTA = "WebGPU"
ARCHIVOS_RESULTADOS = ["resultados_Laptop_i7-6600U.csv",
                       "resultados_webgpu_v3.csv",
                       "resultados_tfjs_v2.csv"]
ARCHIVOS_CONV = ["convergencia_python.csv",
                 "convergencia_webgpu.csv",
                 "convergencia_tfjs.csv"]


# ------------------------------------------------------------
# Carga y tablas
# ------------------------------------------------------------
def cargar(archivos):
    """Lee y concatena los CSV que existan; avisa de los que faltan."""
    partes = []
    for a in archivos:
        if os.path.exists(a):
            partes.append(pd.read_csv(a))
        else:
            print(f"AVISO: no se encontró {a}")
    if not partes:
        raise SystemExit("No hay ningún CSV que cargar.")
    return pd.concat(partes, ignore_index=True)


def agregar_total(df):
    """Añade total_ms = transferencia + warm-up + EPOCHS * ms_epoca_lote.

    Es el tiempo de punta a punta de un entrenamiento de EPOCHS épocas.
    No incluye la compilación de los shaders de la página (se paga una sola vez).
    """
    df = df.copy()
    df["total_ms"] = df["transfer_ms"] + df["warmup_ms"] + EPOCHS * df["ms_epoca_lote"]
    return df


def tabla(df, col):
    """Pivote: una fila por (N, D) y una columna por plataforma."""
    return df.pivot_table(index=["N", "D"], columns="plataforma", values=col)


def speedup(tab):
    """S = T_ref / T_webgpu para cada plataforma de referencia (S > 1: gana WebGPU)."""
    if PROPUESTA not in tab.columns:
        raise SystemExit(f"Falta la plataforma '{PROPUESTA}' en los resultados.")
    ref = [c for c in tab.columns if c != PROPUESTA]
    return pd.DataFrame({f"vs {c}": tab[c] / tab[PROPUESTA] for c in ref})


# ------------------------------------------------------------
# Punto de quiebre (break-even)
# ------------------------------------------------------------
def cruces(x, s):
    """Valores de x donde S cruza 1, interpolando en escala log-log.

    Returns:
        Lista de (x_quiebre, descripcion).
    """
    x = np.asarray(x, float)
    s = np.asarray(s, float)
    salida = []
    for i in range(1, len(s)):
        if (s[i - 1] - 1) * (s[i] - 1) < 0:
            t = -np.log(s[i - 1]) / (np.log(s[i]) - np.log(s[i - 1]))
            xb = np.exp(np.log(x[i - 1]) + t * (np.log(x[i]) - np.log(x[i - 1])))
            salida.append((xb, "WebGPU pasa a ganar" if s[i] > s[i - 1]
                           else "WebGPU pasa a perder"))
    return salida


UMBRAL = 1.2   # S dentro de [1/UMBRAL, UMBRAL] se considera paridad (ruido de medición)


def describir(x, s):
    """Texto con el resultado del análisis de quiebre de una serie.

    Un cruce solo cuenta si S llega a superar UMBRAL en algún punto; de lo contrario
    se reporta como paridad o como que WebGPU no supera a la referencia.
    """
    s = np.asarray(s, float)
    if s.max() < UMBRAL:
        return f"sin cruce significativo: S máximo = {s.max():.2f} (< {UMBRAL})"
    c = cruces(x, s)
    if c:
        return "; ".join(f"{d} en ≈ {xb:,.0f}" for xb, d in c)
    if np.all(s >= 1):
        return "WebGPU gana en todo el rango probado"
    return "sin cruce: WebGPU pierde en todo el rango probado"


def reportar_quiebre(df, col, titulo):
    """Imprime el break-even contra cada referencia, variando N y variando D."""
    sp = speedup(tabla(df, col))
    por_n = sp.xs(10, level="D")        # N = 1e3 ... 1e6 (D = 10)
    por_d = sp.xs(100000, level="N")    # D = 2 ... 100 (N = 100,000)
    print(f"\n=== Punto de quiebre: {titulo} ===")
    for c in sp.columns:
        print(f"  {c}")
        print(f"     variando N (D=10):       {describir(por_n.index, por_n[c])}")
        print(f"     variando D (N=100,000):  {describir(por_d.index, por_d[c])}")


# ------------------------------------------------------------
# Figuras
# ------------------------------------------------------------
def graficar_tiempos(tab):
    """ms por época (por lotes) vs N y vs D, una línea por plataforma."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    por_n = tab.xs(10, level="D")
    por_d = tab.xs(100000, level="N")
    for c in tab.columns:
        ancho = 2.8 if c == PROPUESTA else 1.5
        a1.plot(por_n.index, por_n[c], "o-", label=c, lw=ancho)
        a2.plot(por_d.index, por_d[c], "o-", label=c, lw=ancho)
    a1.set_title("Tiempo por época vs N (D = 10)")
    a1.set_xlabel("Número de filas (N)")
    a2.set_title("Tiempo por época vs D (N = 100,000)")
    a2.set_xlabel("Número de características (D)")
    for ax in (a1, a2):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel("ms por época (protocolo por lotes)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("fig_tiempos.png", dpi=150)
    plt.close()


def graficar_speedup(sp):
    """Speedup de WebGPU vs cada referencia; la línea punteada marca S = 1."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    por_n = sp.xs(10, level="D")
    por_d = sp.xs(100000, level="N")
    for c in sp.columns:
        a1.plot(por_n.index, por_n[c], "o-", label=c)
        a2.plot(por_d.index, por_d[c], "o-", label=c)
    a1.set_title("Speedup de WebGPU vs N (D = 10)")
    a1.set_xlabel("Número de filas (N)")
    a2.set_title("Speedup de WebGPU vs D (N = 100,000)")
    a2.set_xlabel("Número de características (D)")
    for ax in (a1, a2):
        ax.axhline(1, color="k", ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel("S = T_ref / T_webgpu")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("fig_speedup.png", dpi=150)
    plt.close()


def graficar_convergencia(conv, casos=((100000, 10, 50, None), (20640, 8, 200, 0.393767))):
    """MSE por época. Cada caso: (N, D, épocas a mostrar, MSE exacto o None)."""
    estilos = ["-", "--", "-.", ":", "-"]
    fig, axs = plt.subplots(1, len(casos), figsize=(12, 4.5))
    for ax, (N, D, n_epocas, mse_ref) in zip(axs, casos):
        sub = conv[(conv.N == N) & (conv.D == D) & (conv.epoca <= n_epocas)]
        for k, (plat, g) in enumerate(sub.groupby("plataforma")):
            ax.plot(g.epoca, g.mse, estilos[k % len(estilos)], label=plat)
        if mse_ref is not None:
            ax.axhline(mse_ref, color="k", ls=":", lw=1, label="MSE exacto")
        ax.set_yscale("log")
        ax.set_title(f"Convergencia del MSE (N={N:,}, D={D})")
        ax.set_xlabel("Época")
        ax.set_ylabel("MSE")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("fig_convergencia.png", dpi=150)
    plt.close()

# ------------------------------------------------------------
# Programa principal
# ------------------------------------------------------------
if __name__ == "__main__":
    df = agregar_total(cargar(ARCHIVOS_RESULTADOS))

    # 1) Precisión: el MSE debe coincidir entre plataformas
    chk = df.groupby(["N", "D"])["mse"].agg(["min", "max"])
    chk["dif_max"] = chk["max"] - chk["min"]
    print("=== MSE final por dataset (diferencia entre plataformas) ===")
    print(chk.round(6).to_string())

    # 2) Tablas de tiempos y speedup (protocolo por lotes)
    t_lote = tabla(df, "ms_epoca_lote")
    sp = speedup(t_lote)
    t_lote.round(4).to_csv("tabla_tiempos.csv")
    sp.round(3).to_csv("tabla_speedup.csv")
    print("\n=== ms por época (protocolo por lotes) ===")
    print(t_lote.round(3).to_string())
    print("\n=== Speedup S = T_ref / T_webgpu (S > 1: gana WebGPU) ===")
    print(sp.round(2).to_string())

    # 3) Punto de quiebre: solo cálculo, y de punta a punta
    reportar_quiebre(df, "ms_epoca_lote", "tiempo por época (solo cálculo)")
    reportar_quiebre(df, "total_ms",
                     f"tiempo total de {EPOCHS} épocas (transferencia + warm-up + cálculo)")

    # 4) Figuras
    graficar_tiempos(t_lote)
    graficar_speedup(sp)
    if all(os.path.exists(a) for a in ARCHIVOS_CONV):
        graficar_convergencia(cargar(ARCHIVOS_CONV))
    print("\nListo: tabla_tiempos.csv, tabla_speedup.csv, fig_tiempos.png, "
          "fig_speedup.png, fig_convergencia.png")