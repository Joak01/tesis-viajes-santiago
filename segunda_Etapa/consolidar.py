"""Une la población y sus viajes sintéticos -> base_ampliada_personas_ordenado.parquet y base_ampliada_viajes_ordenado.parquet

Las dos tablas se cruzan por `persona`. Los viajes llevan `tipo_dia` (habil o no_habil): cada persona tiene un día de cada tipo."""
import numpy as np
import pandas as pd

from comun import cfg
from modelo import distancias
from poblacion import SALIDA as POBLACION
from simular import FECHA_CENSO, RES

PERSONAS, VIAJES = (cfg.DATOS / f"base_ampliada_{t}_ordenado.parquet" for t in ("personas", "viajes"))
DIAS = ["habil", "no_habil"]
PERIODOS = {"manana": (5, 12), "tarde": (12, 20)}  # hora de inicio; el resto es noche


def main():
    v = pd.concat([pd.read_parquet(cfg.DATOS / f"viajes_censo_{d}_{FECHA_CENSO}_ordenado.parquet") for d in DIAS], ignore_index=True)
    celdas = v["destino"].cat.categories
    D = distancias(celdas).astype("float32")
    v["km"] = D[v["origen"].cat.codes, v["destino"].cat.codes]
    v["periodo"] = pd.Categorical(np.select([v["hora"].between(a, b, inclusive="left") for a, b in PERIODOS.values()],
                                            list(PERIODOS), "noche"))
    v["viaje"] = v.groupby(["tipo_dia", "persona"], observed=True).cumcount() + 1  # orden dentro del día
    v = v.astype({"tipo_dia": "category", "Proposito": "category", "persona": "int32", "viaje": "int8"})
    v = v.rename(columns={"Proposito": "proposito", "origen": f"origen_{RES}", "destino": f"destino_{RES}"})
    columnas = ["persona", "tipo_dia", "viaje", "proposito", "hora", "periodo", f"origen_{RES}", f"destino_{RES}", "km"]
    v[columnas].to_parquet(VIAJES)

    p = pd.read_parquet(POBLACION).set_index("persona")
    for d in DIAS:
        n = v.loc[v["tipo_dia"] == d, "persona"].value_counts()
        p[f"viajes_{d}"] = n.reindex(p.index, fill_value=0).astype("int8")
    p.reset_index().to_parquet(PERSONAS)
    print(f"{PERSONAS}: {len(p):,} personas\n{VIAJES}: {len(v):,} viajes")
    print(v.groupby(["tipo_dia", "periodo"], observed=True).size().unstack().to_string())


if __name__ == "__main__":
    main()
