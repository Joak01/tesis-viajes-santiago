"""base_censo -> poblacion_censo_ordenado.parquet: personas de las comunas de la EOD, con las variables de la simulación."""
import pandas as pd

from comun import ACTIVIDAD, ESTUDIOS, RELACION, cfg, personas_censo, personas_eod

SALIDA = cfg.DATOS / "poblacion_censo_ordenado.parquet"


def main():
    personas = personas_censo()
    personas["persona"] = range(len(personas))  # fila en base_censo_ordenado.parquet
    ubicadas = personas["hogar_7"].notna()
    print(f"{(~ubicadas).sum():,} personas sin manzana ubicable en toda la región, excluidas")
    personas = personas[ubicadas & personas["comuna"].isin(set(personas_eod()["comuna"]))].reset_index(drop=True)
    for col, orden in (("relacion", RELACION), ("estudios", ESTUDIOS), ("actividad", ACTIVIDAD)):
        personas[col] = pd.Categorical(personas[col], orden)
    personas.astype({"comuna": "category"}).to_parquet(SALIDA)
    print(f"{SALIDA}: {len(personas):,} personas, {personas['hogar'].nunique():,} hogares")


if __name__ == "__main__":
    main()
