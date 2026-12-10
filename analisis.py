"""Une los CSV de todas las plataformas y calcula speedup y punto de quiebre.

Entradas (en la raíz del proyecto):
  resultados_Laptop_i7-6600U.csv        (main.py: NumPy y TensorFlow CPU)
  resultados_WebGPU_filas.csv           (index_v1_filas.html)
  resultados_WebGPU_transpuesta.csv     (index.html)
  resultados_tfjs_v2.csv                (tfjs.html: backends webgpu y webgl)
  convergencia_python.csv, convergencia_WebGPU_filas.csv,
  convergencia_WebGPU_transpuesta.csv, convergencia_tfjs.csv

Salidas: tabla_tiempos.csv, tabla_speedup_*.csv, fig_tiempos.png, fig_speedup.png,
fig_convergencia.png y un resumen en consola.
Ejecutar desde la raíz del proyecto:  python analisis.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

EPOCHS = 200
PROPUESTAS = ["WebGPU filas", "WebGPU transpuesta"]
ARCHIVOS_RESULTADOS = ["resultados_Laptop_i7-6600U.csv",
                       "resultados_WebGPU_filas.csv",
                       "resultados_WebGPU_transpuesta.csv",
                       "resultados_tfjs_v2.csv"]
ARCHIVOS_CONV = ["convergencia_python.csv",
                 "convergencia_WebGPU_filas.csv",
                 "convergencia_WebGPU_transpuesta.csv",
                 "convergencia_tfjs.csv"]
MSE_EXACTO_REAL = 0.393767   # lo imprime datos_reales.py
UMBRAL = 1.2                 # S dentro de [1/UMBRAL, UMBRAL] se considera paridad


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
    """Añade total_ms = transferencia + warm-up + EPOCHS * ms_epoca_lote + compilación.

    Es el tiempo de punta a punta de un entrenamiento de EPOCHS épocas. La compilación
    de shaders (compile_ms) solo existe en WebGPU; en TF.js y TensorFlow ya viene
    incluida en el warm-up.
    """
    df = df.copy()
    if "compile_ms" not in df.columns:
        df["compile_ms"] = 0.0
    df["total_ms"] = (df["transfer_ms"] + df["warmup_ms"]
                      + EPOCHS * df["ms_epoca_lote"] + df["compile_ms"].fillna(0))
    return df


def tabla(df, col):
    """Pivote: una fila por (N, D) y una columna por plataforma."""
    return df.pivot_table(index=["N", "D"], columns="plataforma", values=col)


def speedup(tab, propuesta):
    """S = T_ref / T_propuesta contra cada referencia (S > 1: gana la propuesta)."""
    if propuesta not in tab.columns:
        raise SystemExit(f"Falta la plataforma '{propuesta}' en los resultados.")
    ref = [c for c in tab.columns if c not in PROPUESTAS]
    return pd.DataFrame({f"vs {c}": tab[c] / tab[propuesta] for c in ref})


# ------------------------------------------------------------
# Punto de quiebre (break-even)
# ------------------------------------------------------------
def cruces(x, s):
    """Valores de x donde S cruza 1, interpolando en escala log-log."""
    x = np.asarray(x, float)
    s = np.asarray(s, float)
    salida = []
    for i in range(1, len(s)):
        if (s[i - 1] - 1) * (s[i] - 1) < 0:
            t = -np.log(s[i - 1]) / (np.log(s[i]) - np.log(s[i - 1]))
            xb = np.exp(np.log(x[i - 1]) + t * (np.log(x[i]) - np.log(x[i - 1])))
            salida.append((xb, "gana a partir de" if s[i] > s[i - 1]
                           else "pierde a partir de"))
    return salida


def describir(x, s):
    """Texto con el resultado del análisis de quiebre de una serie.

    Un cruce solo cuenta si S supera UMBRAL en algún punto; si no, es paridad o pérdida.
    """
    s = np.asarray(s, float)
    if s.max() < UMBRAL:
        return f"sin cruce significativo: S máximo = {s.max():.2f} (< {UMBRAL})"
    c = cruces(x, s)
    if c:
        return "; ".join(f"{d} ≈ {xb:,.0f}" for xb, d in c)
    if np.all(s >= 1):
        return "gana en todo el rango probado"
    return "sin cruce: pierde en todo el rango probado"


def reportar_quiebre(df, col, titulo):
    """Imprime el break-even de cada propuesta contra cada referencia."""
    tab = tabla(df, col)
    print(f"\n=== Punto de quiebre: {titulo} ===")
    for p in PROPUESTAS:
        sp = speedup(tab, p)
        por_n = sp.xs(10, level="D")        # N = 1e3 ... 1e6 (D = 10)
        por_d = sp.xs(100000, level="N")    # D = 2 ... 100 (N = 100,000)
        print(f"  [{p}]")
        for c in sp.columns:
            print(f"    {c}")
            print(f"       variando N (D=10):       {describir(por_n.index, por_n[c])}")
            print(f"       variando D (N=100,000):  {describir(por_d.index, por_d[c])}")


# ------------------------------------------------------------
# Figuras
# ------------------------------------------------------------
def graficar_tiempos(tab):
    """ms por época (por lotes) vs N y vs D, una línea por plataforma."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    por_n = tab.xs(10, level="D")
    por_d = tab.xs(100000, level="N")
    for c in tab.columns:
        ancho = 2.8 if c in PROPUESTAS else 1.4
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
        ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig("fig_tiempos.png", dpi=150)
    plt.close()


def graficar_speedup(tab):
    """Speedup de cada propuesta (una fila de paneles); la línea punteada marca S = 1."""
    fig, axs = plt.subplots(len(PROPUESTAS), 2, figsize=(12, 4.5 * len(PROPUESTAS)))
    for fila, p in enumerate(PROPUESTAS):
        sp = speedup(tab, p)
        por_n = sp.xs(10, level="D")
        por_d = sp.xs(100000, level="N")
        a1, a2 = axs[fila]
        for c in sp.columns:
            a1.plot(por_n.index, por_n[c], "o-", label=c)
            a2.plot(por_d.index, por_d[c], "o-", label=c)
        a1.set_title(f"Speedup de {p} vs N (D = 10)")
        a1.set_xlabel("Número de filas (N)")
        a2.set_title(f"Speedup de {p} vs D (N = 100,000)")
        a2.set_xlabel("Número de características (D)")
        for ax in (a1, a2):
            ax.axhline(1, color="k", ls="--", lw=1)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylabel("S = T_ref / T_propuesta")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig("fig_speedup.png", dpi=150)
    plt.close()


def graficar_convergencia(conv, casos=((100000, 10, 50, None),
                                       (20640, 8, 200, MSE_EXACTO_REAL))):
    """MSE por época. Cada caso: (N, D, épocas a mostrar, MSE exacto o None)."""
    estilos = ["-", "--", "-.", ":", "-", "--"]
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
        ax.legend(fontsize=7)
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
    t_lote.round(4).to_csv("tabla_tiempos.csv")
    print("\n=== ms por época (protocolo por lotes) ===")
    print(t_lote.round(3).to_string())
    for p in PROPUESTAS:
        sp = speedup(t_lote, p)
        sp.round(3).to_csv(f"tabla_speedup_{p.replace(' ', '_')}.csv")
        print(f"\n=== Speedup S = T_ref / T_{p} (S > 1: gana {p}) ===")
        print(sp.round(2).to_string())

    # 3) Efecto de la transpuesta: filas / transpuesta (>1: la transpuesta es más rápida)
    if all(p in t_lote.columns for p in PROPUESTAS):
        print("\n=== Efecto del diseño: T(filas) / T(transpuesta) ===")
        print((t_lote[PROPUESTAS[0]] / t_lote[PROPUESTAS[1]]).round(2).to_string())
        tr = tabla(df, "transfer_ms")
        print("\n=== Transferencia (ms): filas vs transpuesta ===")
        print(tr[PROPUESTAS].round(1).to_string())

    # 4) Dataset real
    if (20640, 8) in t_lote.index:
        print("\n=== California Housing (N=20,640, D=8): ms por época (por lotes) ===")
        print(t_lote.loc[(20640, 8)].round(3).to_string())

    # 5) Punto de quiebre: solo cálculo, y de punta a punta
    reportar_quiebre(df, "ms_epoca_lote", "tiempo por época (solo cálculo)")
    reportar_quiebre(df, "total_ms",
                     f"tiempo total de {EPOCHS} épocas (transferencia + warm-up + "
                     "cálculo + compilación de shaders)")

    # 6) Figuras
    graficar_tiempos(t_lote)
    graficar_speedup(t_lote)
    if all(os.path.exists(a) for a in ARCHIVOS_CONV):
        graficar_convergencia(cargar(ARCHIVOS_CONV))
    print("\nListo: tablas CSV y fig_tiempos.png, fig_speedup.png, fig_convergencia.png")