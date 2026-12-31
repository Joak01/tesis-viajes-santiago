"""Asignación a manzanas: diferencia con los totales del INE, y prueba con atributos que la asignación no usó."""
import numpy as np
import pandas as pd

from fuentes import VIVIENDA, cfg
from manzanas import SALIDA, asignar_zonas, diferencia, preparar

OCULTAR = {"inmigrantes": ["INMIGRANTES"], "pueblos originarios": ["PUEBLO"], "65 años y más": ["EDAD_65YMAS", "EDAD_15A64"],
           "muros de hormigón": ["P03A_1", "P03A_2", "P03A_3", "P03A_4", "P03A_5", "P03A_6"]}
UNA_DE_CADA = 25  # zonas usadas en la prueba con atributos ocultos


def diferencia_total(x, total, elegida, zonas):
    return sum(diferencia(x[f], total[mz], np.searchsorted(mz, elegida[f])) for f, mz in zonas)


def dentro_de_la_zona(x, total, elegida, zonas):
    """Correlación entre el conteo simulado y el del INE por manzana, descontado lo que explica el tamaño y la zona."""
    simulado, real = [], []
    for filas, mz in zonas:
        cuenta = np.bincount(np.searchsorted(mz, elegida[filas]), x[filas], minlength=len(mz))
        viviendas = np.bincount(np.searchsorted(mz, elegida[filas]), minlength=len(mz))
        esperado = viviendas * x[filas].sum() / len(filas)
        sirve = ~np.isnan(total[mz])
        simulado.append((cuenta - esperado)[sirve])
        real.append((total[mz] - esperado)[sirve])
    return np.corrcoef(np.concatenate(simulado), np.concatenate(real))[0, 1]


def main():
    viviendas, manzanas, atributos, zonas = preparar()
    x, total = viviendas[atributos].to_numpy(), manzanas[atributos].to_numpy(float)
    cupos = manzanas["TOTAL_VIV"].to_numpy(int)

    codigo = pd.Series(manzanas.index, manzanas["ID_MANZENT"])
    final = viviendas[VIVIENDA].merge(pd.read_parquet(SALIDA), on=VIVIENDA)["ID_MANZENT"].map(codigo).to_numpy()
    azar = asignar_zonas(x, total, cupos, zonas, pasos=0)
    real = np.nansum(total, axis=0)
    tabla = pd.DataFrame({"total INE": real, "azar %": 100 * diferencia_total(x, total, azar, zonas) / real,
                          "asignación %": 100 * diferencia_total(x, total, final, zonas) / real}, atributos)
    tabla.loc["todos"] = [real.sum(), *(tabla[c] @ real / real.sum() for c in tabla.columns[1:])]
    print("Diferencia absoluta con el INE, sumada sobre manzanas, como % del total\n")
    print(tabla[tabla["total INE"] > 5_000].round(2).to_string())
    tabla.to_csv(cfg.RESULTADOS.parent / "base_censo/resultados/manzanas.csv", float_format="%.3f")

    muestra = zonas[::UNA_DE_CADA]
    filas = {}
    for nombre, columnas in OCULTAR.items():
        usados = [i for i, a in enumerate(atributos) if a not in columnas]
        oculto = atributos.index(columnas[0])
        sin = asignar_zonas(x[:, usados], total[:, usados], cupos, muestra)
        filas[nombre] = {"azar": dentro_de_la_zona(x[:, oculto], total[:, oculto], azar, muestra),
                         "sin usar el atributo": dentro_de_la_zona(x[:, oculto], total[:, oculto], sin, muestra),
                         "asignación": dentro_de_la_zona(x[:, oculto], total[:, oculto], final, muestra)}
    print("\nCorrelación con el INE de las diferencias entre manzanas de una misma zona\n")
    print(pd.DataFrame(filas).T.round(3).to_string())


if __name__ == "__main__":
    main()
