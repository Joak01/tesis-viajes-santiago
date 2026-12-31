"""Ingreso imputado en el Censo: contra la Casen 2017 (de donde sale) y contra la EOD 2012 (que no se usó)."""
import sys

import numpy as np
import pandas as pd

from base import SALIDA
from fuentes import cfg, personas_casen

sys.path.append(str(cfg.RESULTADOS.parent / "segunda_Etapa"))
import generar_datos
from mapas import mapa

RESULTADOS = cfg.RESULTADOS.parent / "base_censo/resultados"
CUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]
MIN_CASEN, MIN_EOD = 150, 20  # hogares encuestados para comparar una comuna o una celda


def resumen(ingreso, peso):
    orden = np.argsort(ingreso)
    x, w = ingreso[orden] / 1e3, peso[orden] / peso.sum()
    acumulado = np.cumsum(x * w) / np.sum(x * w)
    return {"media": np.sum(x * w), **{f"p{q:.0%}"[:-1]: x[np.searchsorted(np.cumsum(w), q)] for q in CUANTILES},
            "Gini": 1 - np.sum((acumulado + np.r_[0, acumulado[:-1]]) * w)}


def medias(d, zona, minimo):
    g = d.assign(total=d["ingreso_hogar"] * d["factor"]).groupby(zona, observed=True)
    return (g["total"].sum() / g["factor"].sum())[g.size() >= minimo]


def comparar(nombre, encuesta, censo):
    ambos = pd.concat([encuesta.rename("encuesta"), censo.rename("censo")], axis=1, join="inner")
    print(f"{nombre}: correlación {np.log(ambos).corr().iloc[0, 1]:.2f}, de orden "
          f"{ambos.corr(method='spearman').iloc[0, 1]:.2f} ({len(ambos)} zonas)")
    return ambos


def main():
    censo = pd.read_parquet(SALIDA, columns=["hogar", "comuna", "hogar_7", "hogar_8", "ingreso_hogar"])
    censo = censo.drop_duplicates("hogar").assign(factor=1.0)
    casen = personas_casen().drop_duplicates("hogar")
    print("Ingreso monetario mensual del hogar, miles de pesos de 2017\n")
    tabla = pd.DataFrame({n: resumen(d["ingreso_hogar"].to_numpy(float), d["factor"].to_numpy(float))
                          for n, d in (("Casen", casen), ("Censo", censo))}).T
    print(tabla.round(2).to_string(), "\n")

    comparar("Media por comuna, Casen", medias(casen, "comuna", MIN_CASEN), medias(censo, "comuna", 1))

    eod = generar_datos.leer_hogares()
    vacias = {c: np.nan for lugar, par in generar_datos.COORDENADAS.items() if lugar != "hogar" for c in par}
    eod = generar_datos.agregar_h3(eod.assign(**vacias)).rename(columns={
        "h3_hogar_7": "hogar_7", "IngresoHogar": "ingreso_hogar", "FactorHogar": "factor"})
    eod = eod[eod["ingreso_hogar"] > 0]
    en_eod, en_censo = medias(eod, "hogar_7", MIN_EOD), medias(censo, "hogar_7", 1)
    ambos = comparar("Media por celda H3-7, EOD 2012", en_eod, en_censo)
    # Descontada la media de su comuna: lo que la base sabe de cada barrio
    comuna = censo.groupby("hogar_7", observed=True)["comuna"].agg(lambda s: s.mode().iloc[0]).reindex(ambos.index)
    dentro = np.log(ambos) - np.log(ambos).groupby(comuna).transform("mean")
    print(f"  dentro de cada comuna: correlación {dentro.corr().iloc[0, 1]:.2f}")

    por_celda = medias(censo, "hogar_8", 100)
    mapa(list(por_celda.index), {"Ingreso medio del hogar, Censo 2017 con ingreso imputado": por_celda / 1e3},
         "Miles de pesos mensuales", RESULTADOS / "ingreso_h3_8.png")


if __name__ == "__main__":
    main()
