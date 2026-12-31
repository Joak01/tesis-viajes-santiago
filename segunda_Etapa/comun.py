"""EOD y Censo llevados a las mismas variables de persona."""
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import geopandas as gpd
import h3
import numpy as np
import pandas as pd

import config as cfg
import generar_datos

CENSO = cfg.RAIZ / "DATOS/CENSO/censo_2017"
BASE_CENSO = cfg.DATOS / "base_censo_ordenado.parquet"  # la genera ../base_censo

VARIABLES = ["edad", "mujer", "relacion", "estudios", "actividad", "num_personas"]
RELACION = ["jefe", "pareja", "hijo", "otro_pariente", "no_familiar", "servicio"]
ESTUDIOS = ["ninguno", "basica", "media", "tecnica", "universitaria"]
ACTIVIDAD = ["trabaja", "estudia", "jubilado", "hogar", "busca_trabajo", "otra"]


def sin_tildes(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().upper().strip()


def traducir(serie, tabla):
    return serie.map({codigo: nombre for nombre, codigos in tabla.items() for codigo in codigos})


def personas_eod():
    """Todas las personas de la EOD, también las que no viajaron."""
    hogares = generar_datos.leer_hogares()
    hogares["quintil"] = quintil(hogares["IngresoHogar"], hogares["FactorHogar"].fillna(0))
    p = generar_datos.leer_personas().merge(hogares, on="Hogar")
    letra = p["Actividad"].str[0]  # "A;B" (trabaja y estudia) cuenta como trabaja
    salida = pd.DataFrame({
        "Persona": p["Persona"], "Hogar": p["Hogar"], "Viajes": p["Viajes"], "factor": p["FactorPersona"],
        "comuna": p["Comuna"].map(sin_tildes), "dia": p["DiaAsig"],
        "edad": p["Edad"], "mujer": p["sexo"], "num_personas": p["NumPer"],
        "quintil": p["quintil"],
        "relacion": traducir(p["Relacion"], {
            "jefe": ["Jefe(a) de Hogar"], "pareja": ["Cónyuge o pareja"], "hijo": ["Hijo o Hija"],
            "otro_pariente": ["Otro pariente"], "no_familiar": ["No familiar", "Pensionista"],
            "servicio": ["Trabajadora de casa particular"]}),
        "estudios": p["Estudios"].map(dict(enumerate(ESTUDIOS))),
        "actividad": letra.map(dict(zip("ABCDEFG", ["trabaja", "estudia", "jubilado", "hogar",
                                                    "busca_trabajo", "busca_trabajo", "otra"]))),
    })
    coordenadas = p[[c for par in generar_datos.COORDENADAS.values() for c in par if c in p]]
    lugares = {k: v for k, v in generar_datos.COORDENADAS.items() if v[0] in p}
    for lugar in ("origen", "destino"):  # agregar_h3 espera todas las columnas
        coordenadas = coordenadas.assign(**{c: np.nan for c in generar_datos.COORDENADAS[lugar]})
    celdas = generar_datos.agregar_h3(coordenadas)
    for lugar in lugares:
        for res in cfg.RESOLUCIONES:
            salida[f"{lugar}_{res}"] = celdas[f"h3_{lugar}_{res}"]
    return salida


def quintil(ingreso, factor):
    """Quintil de ingreso (0 a 4) dentro de su propia fuente: compara EOD 2012 con Censo 2017 sin ajustar pesos."""
    orden = ingreso.sort_values().index
    parte = factor[orden].cumsum() / factor.sum()
    return np.minimum((parte * 5).astype(int), 4).reindex(ingreso.index)


def personas_censo():
    """Personas de ../base_censo con las variables de la EOD."""
    c = pd.read_parquet(BASE_CENSO)
    hogar = c.drop_duplicates("hogar").set_index("hogar")["ingreso_hogar"]
    actividad = traducir(c["P17"], {"trabaja": [1, 2, 3], "busca_trabajo": [4], "estudia": [5], "hogar": [6],
                                    "jubilado": [7], "otra": [8]})
    estudios = traducir(c["P15"], {"basica": range(1, 7), "media": range(7, 11), "tecnica": [11],
                                   "universitaria": [12, 13, 14]})
    return pd.DataFrame({
        "hogar": c["hogar"], "ID_MANZENT": c["ID_MANZENT"], "comuna": c["nombre_comuna"].astype(object).map(sin_tildes, na_action="ignore"),
        "edad": c["edad"], "mujer": c["mujer"],
        "num_personas": c.groupby("hogar")["edad"].transform("size"), "relacion": c["relacion"].astype(object),
        "estudios": estudios.mask(c["P13"] == 3, "ninguno"),
        # P17 solo se pregunta desde los 15 años
        "actividad": actividad.mask((c["P17"] == 98) & (c["P13"] == 1), "estudia"),
        "quintil": c["hogar"].map(quintil(hogar, pd.Series(1.0, hogar.index))),
        "ingreso_hogar": c["ingreso_hogar"], "ingreso": c["ingreso"],
        **{f"hogar_{res}": c[f"hogar_{res}"] for res in cfg.RESOLUCIONES}})


def manzanas_censo():
    """Población y celda H3 de cada manzana urbana y entidad rural de la RM."""
    m = pd.concat([gpd.read_file(CENSO / f"geometria/R13/{capa}_IND_C17.shp") for capa in ("MANZANA", "ENTIDAD")])
    punto = m.geometry.representative_point()
    m = pd.DataFrame({"comuna": m["NOM_COMUNA"].map(sin_tildes), "personas": m["TOTAL_PERS"].astype(int)})
    for res in cfg.RESOLUCIONES:
        m[f"celda_{res}"] = [h3.latlng_to_cell(y, x, res) for x, y in zip(punto.x, punto.y)]
    return m[m["personas"] > 0].reset_index(drop=True)
