"""Une ingresos y manzanas -> base_censo_ordenado.parquet: personas del Censo 2017 con ingreso, manzana y celda H3."""
import geopandas as gpd
import h3
import pandas as pd

import ingresos
import manzanas
from fuentes import ACTIVIDAD, CARTOGRAFIA, RAMAS, RELACION, TIPO, VIVIENDA, cfg

SALIDA = cfg.DATOS / "base_censo_ordenado.parquet"


def celdas_manzana():
    """Celdas H3 y nombre de comuna de cada manzana urbana y entidad rural."""
    m = pd.concat([gpd.read_file(CARTOGRAFIA / f"{capa}_IND_C17.shp") for capa in ("MANZANA", "ENTIDAD")])
    punto = m.geometry.representative_point()
    salida = pd.DataFrame({"ID_MANZENT": m["MANZENT_I"].astype("int64"), "nombre_comuna": m["NOM_COMUNA"]})
    for res in cfg.RESOLUCIONES:
        salida[f"hogar_{res}"] = [h3.latlng_to_cell(y, x, res) for x, y in zip(punto.x, punto.y)]
    return salida.drop_duplicates("ID_MANZENT")


def main():
    p = pd.read_parquet(ingresos.SALIDA).merge(pd.read_parquet(manzanas.SALIDA), on=VIVIENDA, how="left")
    p = p.merge(celdas_manzana(), on="ID_MANZENT", how="left")
    for columna, nombres in (("relacion", RELACION), ("actividad", ACTIVIDAD), ("rama", RAMAS), ("tipo", TIPO)):
        p[columna] = pd.Categorical.from_codes(p[columna], nombres)
    textos = ["nombre_comuna", *(f"hogar_{r}" for r in cfg.RESOLUCIONES)]
    p = p.astype({c: "category" for c in textos}).rename(columns={"tipo": "tipo_vivienda"})
    p.drop(columns=["NVIV", "NHOGAR", "muros", "techo", "piso", "agua_red"]).to_parquet(SALIDA)
    print(f"{SALIDA}: {len(p):,} personas, {p['hogar'].nunique():,} hogares; "
          f"{p['hogar_7'].isna().mean():.2%} en manzanas que el INE no ubica")


if __name__ == "__main__":
    main()
