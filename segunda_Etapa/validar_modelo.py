"""Valida la simulación con hogares y con celdas de la EOD que el modelo no vio."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, KFold

from atractores import por_celda
from comun import cfg
from modelo import distancias
from refinado import Refinado
from simular import FECHA_EOD, RES, TIPO_DIA, asignar_donantes, cargar_eod, ingreso_celdas, simular


def matriz(o, d, K, peso=None):
    m = np.zeros((K, K))
    np.add.at(m, (o, d), 1 if peso is None else peso)
    return m


def cpc(a, b):
    """Parte común de dos matrices OD (1 = idénticas), igualadas en total de viajes."""
    return np.minimum(a / a.sum(), b / b.sum()).sum()


def resumen_od(real, sim, K, D):
    """real y sim: (propósito, origen, destino). Los regresos al hogar se excluyen aparte porque son triviales."""
    ida_r, ida_s = real[0] != "volver a casa", sim[0] != "volver a casa"
    llegadas = [np.bincount(v[2][i], minlength=K) for v, i in ((real, ida_r), (sim, ida_s))]
    return {"viajes": len(sim[0]), "CPC": cpc(matriz(*real[1:], K), matriz(*sim[1:], K)),
            "CPC sin regresos": cpc(matriz(real[1][ida_r], real[2][ida_r], K), matriz(sim[1][ida_s], sim[2][ida_s], K)),
            "corr. llegadas": np.corrcoef(*llegadas)[0, 1],
            "km mediana": np.median(D[sim[1], sim[2]]), "km media": D[sim[1], sim[2]].mean()}


def columnas(v):
    return v["Proposito"].to_numpy(), v["origen"].to_numpy(), v["destino"].to_numpy()


def notas(P, destino):
    p = P[np.arange(len(P)), destino]
    rango = 1 + (P > p[:, None]).sum(1)
    return {"top1": (rango == 1).mean(), "top5": (rango <= 5).mean(), "top10": (rango <= 10).mean(),
            "log-loss": -np.log(p.clip(1e-9)).mean()}


def main():
    personas, viajes, celdas = cargar_eod()
    atractores, ingreso = por_celda(celdas, RES, FECHA_EOD), ingreso_celdas(celdas)
    K, D = len(celdas), distancias(celdas)
    _, prueba = next(GroupShuffleSplit(1, test_size=0.3, random_state=cfg.SEMILLA).split(personas, groups=personas["Hogar"]))
    ocultos = set(personas["Hogar"].iloc[prueba])
    en_prueba, libres = viajes["Hogar"].isin(ocultos), viajes["segmento"].notna()
    entrena, prueba = (viajes[f & libres].reset_index(drop=True) for f in (~en_prueba, en_prueba))
    print(f"{K} celdas H3-{RES}; {len(ocultos):,} hogares de prueba")

    modelo = Refinado(celdas, atractores, ingreso).ajustar(entrena)
    P, real = modelo.proba(prueba), prueba["destino"].to_numpy()
    print("\nDestino en hogares no vistos, sin regresos al hogar")
    filas = {"logit": notas(np.exp(modelo.logp(prueba)), real), "refinado": notas(P, real)}
    for columna in ("tipo_dia", "segmento"):
        filas |= {f"  {g}": notas(P[f], real[f]) for g, f in prueba.groupby(columna).indices.items()}
    print(pd.DataFrame(filas).T.round(3).to_string())

    print("\nMatriz OD contra los viajes reales de los hogares de prueba")
    receptores, donantes = personas[personas["Hogar"].isin(ocultos)], personas[~personas["Hogar"].isin(ocultos)]
    rng = np.random.default_rng(cfg.SEMILLA)
    for tipo in ("habil", "no_habil"):
        r, q = (p[p["dia"].map(TIPO_DIA) == tipo] for p in (receptores, donantes))
        reales, resto = (viajes[f & (viajes["tipo_dia"] == tipo)] for f in (en_prueba, ~en_prueba))
        sim = simular(modelo, r, asignar_donantes(r, q.assign(factor=1.0), rng), viajes, rng)
        filas = {"real": columnas(reales), "simulada": columnas(sim),
                 "otros hogares reales": columnas(resto.sample(len(reales), random_state=0))}
        print(tipo + "\n" + pd.DataFrame({k: resumen_od(filas["real"], v, K, D) for k, v in filas.items()}).T.round(3).to_string())

    # Polo nuevo: se esconde un tercio de las celdas y se predice cuánto atraen
    print("\nCeldas que el modelo no vio como destino (llegadas predichas vs. reales, sin regresos)")
    todo = viajes[libres].reset_index(drop=True)
    muestra = todo.sample(6_000, random_state=0)
    llegadas = np.bincount(todo["destino"], minlength=K)
    pred = {"logit": np.zeros(K), "refinado": np.zeros(K)}
    for _, tapadas in KFold(3, shuffle=True, random_state=cfg.SEMILLA).split(np.arange(K)):
        visibles = ~np.isin(np.arange(K), tapadas)
        q = Refinado(celdas, atractores, ingreso).ajustar(todo[visibles[todo["destino"]]].reset_index(drop=True), visibles)
        for nombre, p in (("logit", np.exp(q.logp(muestra))), ("refinado", q.proba(muestra))):
            pred[nombre][tapadas] = p.sum(0)[tapadas] * len(todo) / len(muestra)
    top = np.argsort(-llegadas)[:50]
    for nombre, x in pred.items():
        print(f"  {nombre}: correlación {np.corrcoef(x, llegadas)[0, 1]:.3f}, predicho/real en las 50 celdas con más "
              f"llegadas {x[top].sum() / llegadas[top].sum():.2f}")


if __name__ == "__main__":
    main()
