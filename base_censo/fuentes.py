"""Censo 2017 y Casen 2017 de la Región Metropolitana, llevados a las mismas variables."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

import config as cfg

INE = cfg.RAIZ / "DATOS/CAMILA/unzipped/archivos-codigos/archivos"  # solo los archivos del INE
MICRODATOS = INE / "Censo2017_Microdatos_CSV"
MANZANAS = INE / "Censo2017_ManzanaEntidad_CSV/Censo2017_16R_ManzanaEntidad_CSV/Censo2017_Manzanas.csv"
CARTOGRAFIA = INE / "capas_base_r13/R13"
CASEN = cfg.RAIZ / "DATOS/CASEN_2017/casen_2017_rm.parquet"

VIVIENDA = ["ID_ZONA_LOC", "NVIV"]
HOGAR = [*VIVIENDA, "NHOGAR"]
RELACION = ["jefe", "pareja", "hijo", "otro_pariente", "no_familiar", "servicio"]
ACTIVIDAD = ["ocupado", "busca_trabajo", "inactivo"]
# La rama del Censo usa CIIU 4 y la de la Casen CIIU 3: se agrupan por contenido, no por posición
RAMAS = ["agro_pesca", "mineria", "industria", "electricidad_agua", "construccion", "comercio", "alojamiento_comida",
         "transporte_comunicacion", "finanzas", "servicios_empresas", "administracion_publica", "ensenanza", "salud",
         "otros_servicios", "hogares"]
TIPO = ["casa", "departamento", "pieza", "mediagua_choza", "otra"]


def agrupar(serie, tabla):
    """Código original -> posición del grupo; -1 si no tiene."""
    return serie.map({c: i for i, codigos in enumerate(tabla) for c in codigos}).fillna(-1).astype("int8")


def leer_viviendas():
    ruta = MICRODATOS / "Microdato_Censo2017-Viviendas/Microdato_Censo2017-Viviendas-RM.csv"
    columnas = ["COMUNA", "AREA", *VIVIENDA, "P01", "P02", "P03A", "P03B", "P03C", "P04", "P05", "CANT_HOG"]
    v = pd.read_csv(ruta, sep=";", usecols=columnas)
    return v[v["P01"] <= 8].reset_index(drop=True)  # 9 y 10: personas en tránsito y en situación de calle


def leer_personas():
    ruta = MICRODATOS / "Microdato_Censo2017-Personas/Microdato_Censo2017-Personas-RM.csv"
    columnas = [*HOGAR, "P07", "P08", "P09", "P12", "P13", "P15", "P16", "P17", "P18", "ESCOLARIDAD"]
    return pd.read_csv(ruta, sep=";", usecols=columnas, dtype={"P18": str})


def personas_censo():
    p = leer_personas()
    p = p[p["P07"] <= 16].merge(leer_viviendas(), on=VIVIENDA)  # solo viviendas particulares
    return pd.DataFrame({
        **{c: p[c] for c in HOGAR}, "comuna": p["COMUNA"], "rural": (p["AREA"] == 2).astype("int8"),
        "edad": p["P09"], "mujer": (p["P08"] == 2).astype("int8"),
        "relacion": agrupar(p["P07"], [[1], [2, 3, 4], [5, 6], [7, 8, 9, 10, 11, 12, 13, 14], [15], [16]]),
        "escolaridad": p["ESCOLARIDAD"].where((p["ESCOLARIDAD"] < 99) & (p["P09"] >= 15)),
        "actividad": agrupar(p["P17"], [[1, 2, 3], [4], [5, 6, 7, 8]]),
        "rama": agrupar(p["P18"].str.strip(), ["A", "B", "C", "DE", "F", "G", "I", "HJ", "K", "LMN", "O", "P", "Q",
                                               "RSU", "T"]),
        "tipo": agrupar(p["P01"], [[1], [2], [4], [3, 5], [6, 7]]),
        "muros": agrupar(p["P03A"], [[1], [2], [3], [4], [5], [6]]),
        "techo": agrupar(p["P03B"], [[1], [2], [3], [4], [5, 6, 7]]),
        "piso": agrupar(p["P03C"], [[1], [2], [3, 4], [5]]),
        "agua_red": (p["P05"] == 1).astype("int8"),
        "dormitorios": p["P04"].where(p["P04"] <= 6),
        # Para la segunda etapa
        "P13": p["P13"], "P15": p["P15"], "P17": p["P17"],
    })


def personas_casen():
    p = pd.read_parquet(CASEN)
    return pd.DataFrame({
        "hogar": p["folio"], "conglomerado": p["varunit"], "factor": p["expr"], "comuna": p["comuna"],
        "rural": (p["zona"] == 2).astype("int8"), "edad": p["edad"], "mujer": (p["sexo"] == 2).astype("int8"),
        "relacion": agrupar(p["pco1"], [[1], [2, 3], [4, 5, 6], [7, 8, 9, 10, 11, 12, 13], [14], [15]]),
        "escolaridad": p["esc"],
        "actividad": agrupar(p["activ"], [[1], [2], [3]]),
        "rama": agrupar(p["rama1"], [[1, 2], [3], [4], [5], [6], [7], [8], [9], [10], [11], [12], [13], [14],
                                     [15, 17], [16]]),
        "tipo": agrupar(p["v1"], [[1, 2, 3], [4, 5], [6], [7, 8, 9], [10]]),
        "muros": agrupar(p["v2"], [[1], [2], [3], [4], [5], [6]]),
        "techo": agrupar(p["v6"], [[1], [2], [3, 4], [5], [6, 7, 8]]),
        "piso": agrupar(p["v4"], [[1, 2, 3], [5], [4], [6]]),
        "agua_red": p["v20"].isin([1, 2, 3]).astype("int8"),
        "dormitorios": p["v27a"].where(p["v27a"] <= 90).clip(upper=6),
        "ingreso": p["ytotcor"].fillna(0), "ingreso_hogar": p["ymonecorh"],
    })
