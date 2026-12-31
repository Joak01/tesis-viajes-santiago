"""Baselines, tablas y figuras de la tesis a partir de lo que dejó entrenar.py en resultados/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

import config as cfg
from baselines import matriz_od, predecir_entropico, predecir_naive
from datos import agrupar_fuera_de_santiago, cargar_viajes, particionar

MODELOS = {"rf": "Random Forest", "lgbm": "LightGBM", "mlp": "MLP", "autogluon": "AutoGluon",
           "candidatas": "Candidatas"}
SIN_LEAKAGE = "_sin_leakage"
K_MAX = {6: 20, 7: 100, 8: 200}


def error_od(real, predicha):
    """Error medio de viajes por par origen-destino.

    `error_od` es la métrica de la tesis: solo pares con viajes en ambas matrices, así que cada
    modelo se mide sobre pares distintos. `error_od_reales` usa todos los pares con viajes reales
    y sí es comparable entre modelos.
    """
    real, predicha = real.to_numpy(float), predicha.to_numpy(float)
    ambos, reales = (real > 0) & (predicha > 0), real > 0
    return {
        "error_od": np.abs(real - predicha)[ambos].mean(),
        "media_od": real[ambos].mean(),
        "error_od_reales": np.abs(real - predicha)[reales].mean(),
        "media_od_reales": real[reales].mean(),
    }


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(cfg.RESULTADOS / f"{nombre}.png", dpi=150)
    plt.close(fig)


def figura_modelo(clave, titulo, r, y_test, k_max):
    fig, ejes = plt.subplots(2, 2, figsize=(14, 10))
    topk = [(r["rango"] <= k).mean() for k in range(1, k_max + 1)]
    ejes[0, 0].plot(range(1, k_max + 1), topk)
    ejes[0, 0].set(title="Top-K accuracy", xlabel="K", ylabel="Accuracy", ylim=(0, 1))

    ejes[0, 1].hist(r["confianza"], bins=50)
    ejes[0, 1].axvline(r["confianza"].mean(), color="red", ls="--", label=f"Media {r['confianza'].mean():.2f}")
    ejes[0, 1].axvline(np.median(r["confianza"]), color="orange", ls="--",
                       label=f"Mediana {np.median(r['confianza']):.2f}")
    ejes[0, 1].set(title="Confianza de la predicción", xlabel="Probabilidad máxima", ylabel="Viajes")
    ejes[0, 1].legend()

    importancia = cfg.RESULTADOS / f"{clave}_importancia.csv"
    if importancia.exists():
        top = pd.read_csv(importancia, index_col=0).iloc[:, 0].nlargest(15)[::-1]
        ejes[1, 0].barh(top.index, top)
        ejes[1, 0].set(title="Importancia de variables")
    else:
        pd.read_csv(cfg.RESULTADOS / f"{clave}_curvas.csv", index_col=0).plot(ax=ejes[1, 0])
        ejes[1, 0].set(title="Curvas de aprendizaje", xlabel="Época", ylabel="Log-loss")

    top10 = y_test.value_counts().index[:10]
    sns.heatmap(confusion_matrix(y_test, r["pred"], labels=top10), annot=True, fmt="d", cmap="Blues",
                cbar=False, xticklabels=top10, yticklabels=top10, ax=ejes[1, 1])
    ejes[1, 1].set(title="Matriz de confusión, 10 destinos más frecuentes", xlabel="Predicho", ylabel="Real")
    fig.suptitle(titulo)
    guardar(fig, clave)


def figura_matrices(matrices):
    fig, ejes = plt.subplots(2, len(matrices), figsize=(6 * len(matrices), 10), squeeze=False)
    for col, (res, (real, entropico)) in enumerate(matrices.items()):
        tope = np.percentile(real.to_numpy()[real.to_numpy() > 0], 97)
        for eje, matriz, nombre in zip(ejes[:, col], (real, entropico), ("Test", "Modelo entrópico")):
            sns.heatmap(matriz, vmin=0, vmax=tope, cmap="viridis", xticklabels=False, yticklabels=False, ax=eje)
            eje.set(title=f"{nombre}, H3-{res}", xlabel="Destino", ylabel="Origen")
    guardar(fig, "matrices_od_entropico")


def figura_topk(rangos):
    fig, ejes = plt.subplots(1, len(cfg.RESOLUCIONES), figsize=(18, 5), sharey=True)
    for eje, res in zip(ejes, cfg.RESOLUCIONES):
        ks = np.arange(1, K_MAX[res] + 1)
        for modelo, nombre in MODELOS.items():
            if (modelo, res) in rangos:
                eje.plot(ks, [(rangos[modelo, res] <= k).mean() for k in ks], label=nombre)
        eje.set(title=f"H3-{res}", xlabel="K", ylabel="Top-K accuracy", ylim=(0, 1))
        if eje.lines:
            eje.legend()
    guardar(fig, "comparacion_topk")


def main():
    viajes = cargar_viajes()
    filas, matrices, rangos = [], {}, {}
    for res in cfg.RESOLUCIONES:
        train, val, test = particionar(viajes, res)
        origen = viajes.loc[test, f"h3_origen_{res}"]
        destino = viajes.loc[test, f"h3_destino_{res}"]

        naive = predecir_naive(viajes, res, train, test)
        zonas = sorted(set(origen) | set(destino) | set(naive))
        real = matriz_od(origen, destino, zonas)
        filas.append({"modelo": "Naive", "res": res, "accuracy": (naive == destino).mean(),
                      **error_od(real, matriz_od(origen, naive, zonas))})

        entropico, beta = predecir_entropico(viajes, res, train, val, test)
        real = matriz_od(origen, destino, entropico.index)
        filas.append({"modelo": f"Entrópico (beta={beta})", "res": res, **error_od(real, entropico)})
        matrices[res] = real, entropico

        y_test = agrupar_fuera_de_santiago(destino, res)
        origen = agrupar_fuera_de_santiago(origen, res)
        for modelo, nombre in MODELOS.items():
            for variante in ("", SIN_LEAKAGE):
                clave = f"{modelo}{variante}_h3_{res}"
                archivo = cfg.RESULTADOS / f"{clave}.npz"
                if not archivo.exists():
                    continue
                r = dict(np.load(archivo))
                titulo = nombre + (" sin Proposito ni ModoAgregado" if variante else "")
                pred = pd.Series(r["pred"], index=test)
                zonas = sorted(set(origen) | set(y_test) | set(pred))
                filas.append({
                    "modelo": titulo, "res": res,
                    **{("accuracy" if k == 1 else f"top{k}"): (r["rango"] <= k).mean() for k in (1, 3, 5, 10)},
                    "log_loss": -np.log(r["p_real"].clip(1e-15)).mean(),
                    **error_od(matriz_od(origen, y_test, zonas), matriz_od(origen, pred, zonas)),
                })
                figura_modelo(clave, f"{titulo}, H3-{res}", r, y_test, K_MAX[res])
                if not variante:
                    rangos[modelo, res] = r["rango"]

    cfg.RESULTADOS.mkdir(exist_ok=True)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(cfg.RESULTADOS / "metricas.csv", index=False)
    print(tabla.round(3).to_string(index=False))
    figura_matrices(matrices)
    figura_topk(rangos)


if __name__ == "__main__":
    main()
