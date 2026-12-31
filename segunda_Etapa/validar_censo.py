"""Compara los viajes simulados del Censo con la EOD expandida: python validar_censo.py [habil|no_habil].

Deja tablas y mapa en resultados/."""
import sys
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from comun import ACTIVIDAD, ESTUDIOS, cfg
from mapas import mapa
from modelo import distancias
from simular import FECHA_CENSO, RES, cargar_eod
from validar_modelo import cpc, matriz

RESULTADOS = Path(__file__).parent / "resultados"


def main():
    dia = sys.argv[1] if len(sys.argv) > 1 else "habil"
    RESULTADOS.mkdir(exist_ok=True)
    personas, viajes, celdas = cargar_eod()
    personas, viajes = (d[d["dia"].isin(cfg.TIPOS_DIA[dia])] for d in (personas, viajes))
    censo = pd.read_parquet(cfg.DATOS / f"viajes_censo_{dia}_{FECHA_CENSO}_ordenado.parquet")
    poblacion = pd.read_parquet(cfg.DATOS / "poblacion_censo_ordenado.parquet", columns=["edad", "estudios", "actividad"])
    n_censo = len(poblacion)
    K, D = len(celdas), distancias(celdas)
    o, d = censo["origen"].cat.codes.to_numpy(), censo["destino"].cat.codes.to_numpy()
    eo, ed, w = viajes["origen"].to_numpy(), viajes["destino"].to_numpy(), viajes["factor"].to_numpy()
    ida, ida_e = (censo["Proposito"] != "volver a casa").to_numpy(), (viajes["Proposito"] != "volver a casa").to_numpy()

    # Tamaño efectivo de la EOD: una muestra así de la propia simulación marca el CPC que cabe esperar
    rng = np.random.default_rng(cfg.SEMILLA)
    muestra = rng.choice(len(censo), int(w.sum() ** 2 / (w ** 2).sum()), replace=False)
    print(f"{'':28s}{'Censo vs. EOD':>15s}{'azar muestral':>15s}")
    for res in (RES, RES - 1):
        padres = pd.factorize(pd.Series([h3.cell_to_parent(c, res) for c in celdas]))[0]
        n = padres.max() + 1
        for nombre, i, j in (("CPC", slice(None), slice(None)), ("CPC sin regresos", ida, ida_e)):
            m = np.zeros(len(censo), bool)
            m[muestra] = True
            sim = matriz(padres[o[i]], padres[d[i]], n)
            eod = matriz(padres[eo[j]], padres[ed[j]], n, w[j])
            azar = matriz(padres[o[i][m[i]]], padres[d[i][m[i]]], n)
            print(f"{nombre + f' H3-{res}':28s}{cpc(sim, eod):15.3f}{cpc(sim, azar):15.3f}")

    llega_e, llega_c = np.bincount(ed[ida_e], w[ida_e], K), np.bincount(d[ida], minlength=K)
    media = lambda x, p=None: np.average(x, weights=p)
    tabla = pd.DataFrame({
        "EOD": [w.sum() / personas["factor"].sum(), media(D[eo, ed], w), media(D[eo, ed][ida_e], w[ida_e]), media(eo == ed, w)],
        "Censo": [len(censo) / n_censo, D[o, d].mean(), D[o, d][ida].mean(), np.mean(o == d)],
    }, index=["viajes por persona", "km por viaje", "km por viaje, sin regresos", "viajes en la misma celda"])
    print("\n" + tabla.round(3).to_string())
    print(f"Correlación de llegadas por celda, sin regresos: {np.corrcoef(llega_e, llega_c)[0, 1]:.3f}")
    poblacion["factor"] = 1
    print("\nComposición de la población (%), actividad desde los 15 años")
    for var, orden in (("edad", None), ("estudios", ESTUDIOS), ("actividad", ACTIVIDAD)):
        col = {}
        for n, p in (("EOD", personas), ("Censo", poblacion)):
            p = p[p["edad"] >= 15] if var == "actividad" else p
            llave = pd.cut(p["edad"], [0, 15, 25, 45, 65, 120], right=False) if var == "edad" else p[var].astype(object)
            col[n] = 100 * p.groupby(llave, observed=True)["factor"].sum() / p.loc[llave.notna(), "factor"].sum()
        t = pd.DataFrame(col).round(1)
        print((t.loc[orden] if orden else t).to_string())
    prop = pd.DataFrame({"EOD": viajes.groupby("Proposito")["factor"].sum() / w.sum(),
                         "Censo": censo["Proposito"].value_counts(normalize=True)}) * 100
    print("\nPropósitos (%)\n" + prop.round(1).sort_values("EOD", ascending=False).to_string())
    prop.to_csv(RESULTADOS / f"propositos_{dia}.csv")
    tabla.to_csv(RESULTADOS / f"indicadores_{dia}.csv")
    mapa(celdas, {"EOD 2012 expandida": 100 * llega_e / llega_e.sum(), "Censo 2017 simulado": 100 * llega_c / llega_c.sum()},
         "% de los viajes que llegan, sin regresos al hogar", RESULTADOS / f"llegadas_eod_censo_{dia}.png")


if __name__ == "__main__":
    main()
