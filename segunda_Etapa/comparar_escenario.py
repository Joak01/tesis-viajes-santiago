"""python comparar_escenario.py base.parquet escenario.parquet: cambio en las llegadas por celda, sin regresos al hogar."""
import sys
from pathlib import Path

import pandas as pd

from comun import cfg
from mapas import mapa
from validar_censo import RESULTADOS


def llegadas(archivo):
    v = pd.read_parquet(cfg.DATOS / archivo, columns=["segmento", "destino"])
    return v.dropna(subset=["segmento"]).groupby(["destino", "segmento"], observed=False).size().unstack()


def main():
    base, escenario = map(llegadas, sys.argv[1:3])
    cambio = (escenario - base).sum(axis=1)
    t = pd.DataFrame({"base": base.sum(axis=1), "cambio": cambio})
    t["cambio_%"] = 100 * t["cambio"] / t["base"]
    print("Celdas que más ganan y más pierden\n" + pd.concat([t.nlargest(3, "cambio"), t.nsmallest(5, "cambio")]).round(1).to_string())
    gana = cambio.idxmax()
    print(f"\nCambio en {gana} por propósito\n" + (escenario - base).loc[gana].sort_values(ascending=False).head(6).to_string())
    nombre = Path(sys.argv[2]).stem.replace("viajes_censo_", "").replace("_ordenado", "")
    RESULTADOS.mkdir(exist_ok=True)
    mapa(list(t.index), {f"Escenario {nombre}": cambio.to_numpy()}, "Cambio en viajes que llegan por día hábil",
         RESULTADOS / f"escenario_{nombre}.png", divergente=True)


if __name__ == "__main__":
    main()
