"""Asigna cada vivienda del Censo a una manzana de su zona -> manzana_vivienda_ordenado.parquet

El INE publica cuántas viviendas, hogares y personas de cada tipo hay en cada manzana. Se parte de una asignación al azar
con el número correcto de viviendas por manzana y se intercambian pares mientras baje la diferencia con esos totales
(recocido simulado, sin solver)."""
from concurrent.futures import ThreadPoolExecutor

import numba
import numpy as np
import pandas as pd

from fuentes import MANZANAS, VIVIENDA, cfg, leer_personas, leer_viviendas

SALIDA = cfg.DATOS / "manzana_vivienda_ordenado.parquet"
PASOS_POR_VIVIENDA = 5_000
TEMPERATURA = (2.0, 0.05)  # en unidades de diferencia: viviendas, hogares o personas
HILOS = 4


def atributos_vivienda():
    """Aporte de cada vivienda a los totales que el INE publica por manzana, con los mismos nombres."""
    v, p = leer_viviendas(), leer_personas()
    ocupada = (v["P01"] != 8) & (v["P02"] == 1)
    a = {"VIV_COL": v["P01"] == 8, "VPOMP": ocupada, "CANT_HOG": v["CANT_HOG"].where(v["CANT_HOG"] < 98, 0)}
    for pregunta, codigos in (("P01", 7), ("P03A", 6), ("P03B", 7), ("P03C", 5), ("P05", 4)):
        a |= {f"{pregunta}_{k}": v[pregunta] == k for k in range(1, codigos + 1)}
    muros, techo, piso = v["P03A"], v["P03B"], v["P03C"]
    completa = (muros < 98) & (techo < 98) & (piso < 98)
    irrecuperable = completa & ((muros == 6) | techo.isin([6, 7]) | (piso == 5))
    aceptable = completa & (muros <= 3) & (techo <= 3) & (piso == 1)
    a |= {"MATIRREC": irrecuperable, "MATACEP": aceptable, "MATREC": completa & ~irrecuperable & ~aceptable}

    edad = p["P09"]
    personas = pd.DataFrame({
        "HOMBRES": p["P08"] == 1, "MUJERES": p["P08"] == 2, "EDAD_0A5": edad <= 5, "EDAD_6A14": edad.between(6, 14),
        "EDAD_15A64": edad.between(15, 64), "EDAD_65YMAS": edad >= 65,
        "INMIGRANTES": p["P12"].between(3, 8), "PUEBLO": p["P16"] == 1}).astype("int32")
    personas = personas.groupby([p[c] for c in VIVIENDA]).sum()
    return v[VIVIENDA].assign(**{k: x.astype("int32") for k, x in a.items()}) \
        .join(personas, on=VIVIENDA).fillna(0).astype("int32")


def leer_manzanas():
    m = pd.read_csv(MANZANAS, sep=";", dtype=str)
    return m[m["REGION"] == "13"].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)  # "*" (reservado) -> NaN


@numba.njit(nogil=True)
def intercambiar(x, total, conocido, manzana, pasos, t_inicial, t_final, semilla):
    np.random.seed(semilla)
    n, k = x.shape
    suma = np.zeros(total.shape, np.int32)
    for i in range(n):
        suma[manzana[i]] += x[i]
    for paso in range(pasos):
        temperatura = t_inicial * (t_final / t_inicial) ** (paso / pasos)
        i, j = np.random.randint(n), np.random.randint(n)
        a, b = manzana[i], manzana[j]
        if a == b:
            continue
        cambio = 0
        for r in range(k):
            dif = x[j, r] - x[i, r]
            if dif:
                if conocido[a, r]:
                    e = suma[a, r] - total[a, r]
                    cambio += abs(e + dif) - abs(e)
                if conocido[b, r]:
                    e = suma[b, r] - total[b, r]
                    cambio += abs(e - dif) - abs(e)
        if cambio <= 0 or np.random.random() < np.exp(-cambio / temperatura):
            suma[a] += x[j] - x[i]
            suma[b] += x[i] - x[j]
            manzana[i], manzana[j] = b, a


def asignar(x, total, cupos, semilla, pasos=PASOS_POR_VIVIENDA):
    """Posición de la manzana de cada vivienda de una zona."""
    manzana = np.random.default_rng(semilla).permutation(np.repeat(np.arange(len(cupos)), cupos))
    if len(cupos) > 1:
        conocido = ~np.isnan(total)
        intercambiar(x, np.where(conocido, total, 0).astype(np.int32), conocido, manzana, pasos * len(x), *TEMPERATURA,
                     semilla)
    return manzana


def diferencia(x, total, manzana):
    """Suma de diferencias absolutas con los totales del INE, por atributo."""
    suma = np.zeros(total.shape)
    np.add.at(suma, manzana, x)
    return np.nansum(np.abs(suma - total), axis=0)


def preparar():
    """Por zona: posiciones de sus viviendas y manzanas. Junto con las tablas completas."""
    viviendas, manzanas = atributos_vivienda(), leer_manzanas()
    atributos = [c for c in viviendas if c not in VIVIENDA]
    por_manzana = manzanas.groupby("ID_ZONA_LOC").indices
    zonas = [(filas, por_manzana[z]) for z, filas in viviendas.groupby("ID_ZONA_LOC").indices.items()]
    return viviendas, manzanas, atributos, sorted(zonas, key=lambda z: -len(z[0]))


def asignar_zonas(x, total, cupos, zonas, pasos=PASOS_POR_VIVIENDA):
    """Manzana (posición en la tabla) de cada vivienda. Las zonas son independientes y se reparten en hilos."""
    elegida = np.full(len(x), -1)

    def una(zona):
        filas, mz = zona
        elegida[filas] = mz[asignar(x[filas], total[mz], cupos[mz], cfg.SEMILLA, pasos)]

    with ThreadPoolExecutor(HILOS) as hilos:
        list(hilos.map(una, zonas))
    return elegida


def main():
    viviendas, manzanas, atributos, zonas = preparar()
    elegida = asignar_zonas(viviendas[atributos].to_numpy(), manzanas[atributos].to_numpy(float),
                            manzanas["TOTAL_VIV"].to_numpy(int), zonas)
    viviendas[VIVIENDA].assign(ID_MANZENT=manzanas["ID_MANZENT"].to_numpy()[elegida]).to_parquet(SALIDA)
    print(f"{SALIDA}: {len(viviendas):,} viviendas en {len(np.unique(elegida)):,} manzanas y entidades")


if __name__ == "__main__":
    main()
