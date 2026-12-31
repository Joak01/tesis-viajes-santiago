"""EOD 2012 + OpenStreetMap -> data_{habil,viernes,no_habil}_pois_ordenado.csv"""
import sys
from collections import Counter

import h3
import numpy as np
import pandas as pd
from pyproj import Transformer
from pyrosm import OSM

import config as cfg

sys.path.append(str(cfg.AVES_SRC))
from aves.data import eod

COORDENADAS = {
    "origen": ("OrigenCoordX", "OrigenCoordY"),
    "destino": ("DestinoCoordX", "DestinoCoordY"),
    "hogar": ("DirCoordX", "DirCoordY"),
    "actividad": ("DirActividadCoordX", "DirActividadCoordY"),
    "estudios": ("DirEstudiosCoordX", "DirEstudiosCoordY"),
}


def leer_hogares():
    hogares = eod.read_homes(cfg.EOD)
    montos = ["MontoDiv", "MontoArr", "IngresoHogar"]
    hogares[montos] = hogares[montos] / cfg.UF_EN_PESOS
    return hogares


def leer_personas():
    p = eod.read_people(cfg.EOD)
    licencia = p["LicenciaConducir"]
    p["LicenciaConducir"] = np.select(
        [licencia.str.contains("1"), licencia.str.contains("[26]"), licencia.str.contains("[345]")],
        [0, 2, 1],  # sin licencia, profesional, común
        default=-1,
    )
    p["Edad"] = cfg.ANIO_EOD - p["AnoNac"]
    p["sexo"] = (p["Sexo"].str.lower() != "hombre").astype(int)
    p["Estudios"] = pd.cut(p["Estudios"], [0, 1, 4, 8, 10, 11], labels=False)
    for col in ["PaseEscolar", "AdultoMayor", "ConoceTransantiago"]:
        p[col] = (p[col] == 1).astype(int)
    p["TieneBip"] = p[["TarjetaBip", "Tarjeta2Bip"]].notna().any(axis=1).astype(int)
    p["UsaTransantiago"] = p["NoUsaTransantiago"].isna().astype(int)
    montos = ["Ingreso", "IngresoFinal"]
    p[montos] = p[montos] / cfg.UF_EN_PESOS
    return p.drop(columns=["AnoNac", "Sexo", "TarjetaBip", "Tarjeta2Bip", "NoUsaTransantiago"])


def leer_viajes():
    v = eod.read_trips(cfg.EOD).rename(columns={"TipoDia": "TipoDiaViaje"})
    hora = v["HoraIni"].dt.components
    v["HoraIni"] = hora["hours"] + hora["minutes"] / 60
    return v


def agregar_h3(df):
    a_lonlat = Transformer.from_crs("EPSG:32719", "EPSG:4326", always_xy=True)
    for lugar, (x, y) in COORDENADAS.items():
        validas = df[x].notna() & df[y].notna()
        df.loc[validas, x], df.loc[validas, y] = a_lonlat.transform(df.loc[validas, x], df.loc[validas, y])
        for res in cfg.RESOLUCIONES:
            df.loc[validas, f"h3_{lugar}_{res}"] = [
                h3.latlng_to_cell(lat, lon, res) for lon, lat in zip(df.loc[validas, x], df.loc[validas, y])
            ]
    return df


def leer_pois():
    centroides = OSM(str(cfg.OSM_PBF), bounding_box=cfg.BBOX_SANTIAGO).get_pois().geometry.centroid
    return pd.DataFrame({"lon": centroides.x, "lat": centroides.y})


def agregar_top_pois(df, pois):
    """Por cada anillo k en torno al origen, la celda de Santiago con más POIs."""
    for res in cfg.RESOLUCIONES:
        celdas = (h3.latlng_to_cell(lat, lon, res) for lat, lon in zip(pois["lat"], pois["lon"]))
        conteo = Counter(c for c in celdas if h3.cell_to_parent(c, 4) in cfg.CELDAS_SANTIAGO)
        origen = df[f"h3_origen_{res}"]
        for k in cfg.ANILLOS_POI:
            top = {
                celda: max(h3.grid_ring(celda, k), key=conteo.__getitem__)
                for celda in origen.unique()
            }
            df[f"top_pois_h3_{res}_ring_{k}"] = origen.map(top)
    return df


def main():
    viajes = (
        leer_personas()
        .merge(leer_hogares(), on="Hogar")
        .merge(leer_viajes().drop(columns="Hogar"), on="Persona")
        .sort_values(["Persona", "Viaje"], ignore_index=True)
    )
    viajes = agregar_h3(viajes)

    cfg.DATOS.mkdir(exist_ok=True)
    pois = leer_pois()
    pois.to_csv(cfg.DATOS / "pois_santiago_ordenado.csv", index=False)
    viajes = agregar_top_pois(viajes, pois)

    for tipo, dias in cfg.TIPOS_DIA.items():
        parte = viajes[viajes["DiaAsig"].isin(dias)]
        parte.to_csv(cfg.DATOS / f"data_{tipo}_pois_ordenado.csv", index=False)
        print(f"{tipo}: {len(parte):,} viajes")


if __name__ == "__main__":
    main()
