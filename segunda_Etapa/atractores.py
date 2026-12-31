"""OpenStreetMap + Metro + Censo -> atractores_ordenado.csv: puntos con categoría, cantidad y fecha de apertura.

Un escenario es otro CSV con las mismas columnas (lat, lon, categoria, cantidad, desde), que se suma a la tabla.
Una cantidad negativa quita atracción. Las categorías terminadas en _m2 van en miles de m²; el resto, en unidades."""
import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from pyrosm import OSM

from comun import cfg, manzanas_censo

SALIDA = cfg.DATOS / "atractores_ordenado.csv"
METRO = cfg.RAIZ / "DATOS/metro/Estaciones_actuales_Metro_de_Santiago..shp"
BBOX = [-71.35, -34.0, -70.40, -33.10]
APERTURA_METRO = {"Linea 6": "2017-11-02", "Linea 3": "2019-01-22"}  # las demás son anteriores a la EOD

PUNTOS = {
    "comercio": ("shop", None),  # todas las tiendas, salvo las categorías de abajo
    "supermercado": ("shop", ["supermarket", "department_store", "wholesale"]),
    "gastronomia": ("amenity", ["restaurant", "fast_food", "cafe", "bar", "pub", "food_court"]),
    "escolar": ("amenity", ["school", "kindergarten"]),
    "superior": ("amenity", ["university", "college"]),
    "salud": ("amenity", ["hospital", "clinic", "doctors", "dentist", "pharmacy"]),
    "servicios": ("amenity", ["bank", "post_office", "townhall", "courthouse", "police", "marketplace"]),
    "oficina": ("office", None),
    "ocio": ("leisure", ["park", "sports_centre", "fitness_centre", "stadium", "sports_hall"]),
    "cultura": ("amenity", ["cinema", "theatre", "community_centre", "library", "place_of_worship"]),
}
SUPERFICIES = {  # huella por número de pisos en los edificios
    "mall_m2": ("shop", ["mall"]),
    "superior_m2": ("amenity", ["university", "college"]),
    "hospital_m2": ("amenity", ["hospital"]),
    "oficina_m2": ("building", ["office", "commercial"]),
    "industria_m2": ("landuse", ["industrial"]),
    "suelo_comercial_m2": ("landuse", ["commercial", "retail"]),
}
CATEGORIAS = [*PUNTOS, *SUPERFICIES, "metro", "poblacion"]


def leer_osm():
    osm = OSM(str(cfg.OSM_PBF), bounding_box=BBOX)
    # En una sola consulta, pyrosm descarta polígonos al mezclar llaves abiertas (True) con listas de valores.
    consultas = [{"amenity": True, "shop": True, "office": True, "leisure": True},
                 {"building": SUPERFICIES["oficina_m2"][1],
                  "landuse": SUPERFICIES["industria_m2"][1] + SUPERFICIES["suelo_comercial_m2"][1]}]
    partes = []
    for filtro in consultas:
        g = osm.get_data_by_custom_criteria(custom_filter=filtro, filter_type="keep",
                                            keep_nodes=True, keep_ways=True, keep_relations=True)
        plano = g.geometry.to_crs("EPSG:32719")
        centro = plano.centroid.to_crs("EPSG:4326")
        d = pd.DataFrame(g).reindex(columns=[*filtro, "building:levels", "start_date"])
        partes.append(d.assign(lat=centro.y, lon=centro.x, m2=plano.area))
    d = pd.concat(partes, ignore_index=True)
    anio = d["start_date"].astype(str).str.extract(r"((?:18|19|20)\d\d)")[0]
    return d.assign(desde=anio + "-01-01", pisos=pd.to_numeric(d["building:levels"], errors="coerce").fillna(1))


def construir():
    osm = leer_osm()
    partes = []
    especiales = [v for llave, valores in [*PUNTOS.values(), *SUPERFICIES.values()] if llave == "shop" and valores for v in valores]
    for categoria, (llave, valores) in PUNTOS.items():
        filas = osm[llave].isin(valores) if valores else osm[llave].notna() & ~osm[llave].isin(especiales)
        partes.append(osm.loc[filas, ["lat", "lon", "desde"]].assign(categoria=categoria, cantidad=1.0))
    for categoria, (llave, valores) in SUPERFICIES.items():
        d = osm[osm[llave].isin(valores) & (osm["m2"] > 0)]
        pisos = d["pisos"] if llave == "building" else 1
        partes.append(d[["lat", "lon", "desde"]].assign(categoria=categoria, cantidad=d["m2"] * pisos / 1000))

    metro = gpd.read_file(METRO).to_crs("EPSG:4326")
    partes.append(pd.DataFrame({"lat": metro.geometry.y, "lon": metro.geometry.x, "categoria": "metro", "cantidad": 1.0,
                                "desde": metro["linea"].map(APERTURA_METRO)}))
    tabla = pd.concat(partes, ignore_index=True)
    tabla.to_csv(SALIDA, index=False)
    print(tabla.groupby("categoria")["cantidad"].agg(["size", "sum"]).round(0).to_string())


def por_celda(celdas, res, fecha, escenario=None):
    """Cantidad de cada categoría en cada celda, con lo que existía en esa fecha."""
    tabla = pd.concat([pd.read_csv(f) for f in ([SALIDA, escenario] if escenario else [SALIDA])], ignore_index=True)
    desconocidas = set(tabla["categoria"]) - set(CATEGORIAS)
    if desconocidas:
        raise ValueError(f"Categorías desconocidas: {desconocidas}. Válidas: {CATEGORIAS}")
    tabla = tabla[tabla["desde"].isna() | (tabla["desde"] <= fecha)]
    tabla["celda"] = [h3.latlng_to_cell(a, o, res) for a, o in zip(tabla["lat"], tabla["lon"])]
    m = tabla.pivot_table(index="celda", columns="categoria", values="cantidad", aggfunc="sum", fill_value=0)
    m = m.reindex(index=celdas, columns=CATEGORIAS, fill_value=0).astype(float)
    m["poblacion"] = manzanas_censo().groupby(f"celda_{res}")["personas"].sum().reindex(celdas).fillna(0) / 1000
    return m.clip(lower=0)


if __name__ == "__main__":
    construir()
