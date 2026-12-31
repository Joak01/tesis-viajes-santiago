"""Un día de viajes para cada persona del Censo -> viajes_censo_<dia>_<fecha>[_<escenario>]_ordenado.parquet

python simular.py [--dia habil|no_habil|viernes] [--fecha 2017-04-19] [--escenario escenarios/archivo.csv]
                  [--modelo autogluon|lightgbm|logit]"""
import argparse
from pathlib import Path

import h3
import joblib
import numpy as np
import pandas as pd

from atractores import por_celda
from comun import cfg, generar_datos, manzanas_censo, personas_eod
from modelo import segmento
from poblacion import SALIDA as POBLACION

RES = 7
MODELOS = {"autogluon": cfg.DATOS / "modelo_destinos_ordenado.joblib",  # los genera entrenar_destinos.py
           "lightgbm": cfg.DATOS / "modelo_destinos_lightgbm_ordenado.joblib"}
FECHA_EOD, FECHA_CENSO = "2012-12-31", "2017-04-19"
# De más a menos parecido
LLAVES = [["actividad", "tramo", "mujer", "estudios", "quintil"], ["actividad", "tramo", "mujer", "estudios"],
          ["actividad", "tramo"], ["tramo", "mujer"]]
MIN_DONANTES = 10
LOTE = 20_000  # viajes por lote
TIPO_DIA = {dia: tipo for tipo, dias in cfg.TIPOS_DIA.items() for dia in dias}


def viajes_eod(personas):
    """Viajes de la EOD con celda de origen y destino, unidos a su persona."""
    viajes = generar_datos.leer_viajes()[["Persona", "Viaje", "Proposito", "HoraIni", "OrigenCoordX", "OrigenCoordY",
                                          "DestinoCoordX", "DestinoCoordY"]]
    resto = {c: np.nan for lugar in ("hogar", "actividad", "estudios") for c in generar_datos.COORDENADAS[lugar]}
    viajes = generar_datos.agregar_h3(viajes.assign(**resto))
    viajes = viajes.rename(columns={f"h3_origen_{RES}": "origen", f"h3_destino_{RES}": "destino"})
    viajes = viajes[["Persona", "Viaje", "Proposito", "HoraIni", "origen", "destino"]].merge(personas, on="Persona")
    viajes = viajes.rename(columns={"HoraIni": "hora"}).assign(tipo_dia=viajes["dia"].map(TIPO_DIA))
    viajes["segmento"] = segmento(viajes["Proposito"], viajes["edad"], viajes["estudios"])
    return viajes.sort_values(["Persona", "Viaje"], ignore_index=True)


def cargar_eod():
    """Personas y viajes de la EOD dentro del área de estudio, y las celdas que la componen."""
    personas = personas_eod().rename(columns={f"hogar_{RES}": "celda_hogar"})
    personas["tramo"] = tramo(personas["edad"])
    viajes = viajes_eod(personas)
    m = manzanas_censo()
    pobladas = set(m.loc[m["comuna"].isin(set(personas["comuna"])), f"celda_{RES}"])
    cerca = {c for madre in cfg.CELDAS_SANTIAGO for c in h3.cell_to_children(madre, RES)}
    celdas = sorted(pobladas | (cerca & (set(viajes["destino"].dropna()) | set(viajes["origen"].dropna()))))
    indice = {c: i for i, c in enumerate(celdas)}
    for d, cols in ((personas, ["celda_hogar"]), (viajes, ["celda_hogar", "origen", "destino"])):
        for c in cols:
            d[c] = d[c].map(indice).fillna(-1).astype(int)
    # Se usa el día completo de cada persona o nada
    dentro = (viajes[["celda_hogar", "origen", "destino"]] >= 0).all(axis=1) & viajes["Proposito"].notna()
    viajes = viajes[dentro.groupby(viajes["Persona"]).transform("all")].reset_index(drop=True)
    personas = personas[(personas["celda_hogar"] >= 0) & ((personas["Viajes"] == 0) | personas["Persona"].isin(viajes["Persona"]))]
    return personas.reset_index(drop=True), viajes, celdas


def tramo(edad):
    return pd.cut(edad, [-1, 5, 13, 18, 24, 44, 64, 200], labels=False)


def asignar_donantes(receptores, donantes, rng):
    """Persona de la EOD cuyo día copia cada receptor, sorteada según su factor de expansión."""
    elegido = np.full(len(receptores), -1)
    ids, factor = donantes["Persona"].to_numpy(), donantes["factor"].to_numpy(float)
    for llave in LLAVES:
        grupos = donantes.groupby(llave, observed=True).indices
        pendientes = np.flatnonzero(elegido < 0)
        for g, filas in receptores.iloc[pendientes].groupby(llave, observed=True).indices.items():
            posibles = grupos.get(g, [])
            if len(posibles) >= MIN_DONANTES:
                p = factor[posibles] / factor[posibles].sum()
                elegido[pendientes[filas]] = ids[rng.choice(posibles, len(filas), p=p)]
    return elegido


DE_LA_PERSONA = ["celda_hogar", "edad", "mujer", "estudios", "actividad", "relacion", "quintil", "num_personas"]


def simular(modelo, receptores, donante, viajes, rng):
    """Encadena el día copiado: "volver a casa" va al hogar, trabajo y estudio se repiten, el resto lo elige el modelo."""
    base = receptores[DE_LA_PERSONA].reset_index(drop=True)
    base["persona"], base["donante"] = np.arange(len(base)), donante
    del_viaje = viajes[["Persona", "Viaje", "Proposito", "hora", "tipo_dia"]].rename(columns={"Persona": "donante"})
    v = base.merge(del_viaje, on="donante").sort_values(["persona", "Viaje"], ignore_index=True)
    v["segmento"] = segmento(v["Proposito"], v["edad"], v["estudios"])
    a_casa = (v["Proposito"] == "volver a casa").to_numpy()
    # Segundo viaje "Al trabajo" o "Al estudio" de la persona: vuelve al mismo lugar
    fijo = v["Proposito"].isin(["Al trabajo", "Al estudio"])
    primero = pd.Series(v.index, v.index).where(fijo).groupby([v["persona"], v["Proposito"]]).transform("min")
    primero = primero.fillna(-1).to_numpy(int)
    repite = fijo.to_numpy() & (primero != v.index)

    hogar = v["celda_hogar"].to_numpy()
    orden = v.groupby("persona").cumcount().to_numpy()
    o, d = np.empty(len(v), int), np.empty(len(v), int)
    for paso in range(orden.max() + 1):
        k = np.flatnonzero(orden == paso)
        o[k] = hogar[k] if paso == 0 else d[k - 1]
        d[k[a_casa[k]]] = hogar[k[a_casa[k]]]
        d[k[repite[k]]] = d[primero[k[repite[k]]]]
        libres = k[~a_casa[k] & ~repite[k]]
        for b in np.array_split(libres, max(1, len(libres) // LOTE)):
            if len(b):
                d[b] = modelo.sortear(v.iloc[b].assign(origen=o[b]), rng.integers(2**31))
    return v.assign(origen=o, destino=d)[["persona", "Viaje", "Proposito", "segmento", "tipo_dia", "hora", "celda_hogar",
                                          "origen", "destino"]]


def ingreso_celdas(celdas):
    """Ingreso medio del hogar en cada celda, según ../base_censo."""
    c = pd.read_parquet(POBLACION, columns=["hogar", f"hogar_{RES}", "ingreso_hogar"]).drop_duplicates("hogar")
    ingreso = c.groupby(f"hogar_{RES}", observed=True)["ingreso_hogar"].mean().reindex(celdas)
    return ingreso.fillna(ingreso.median()).to_numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dia", choices=list(cfg.TIPOS_DIA), default="habil")
    parser.add_argument("--fecha", default=FECHA_CENSO, help="los atractores abiertos después no cuentan")
    parser.add_argument("--escenario", help="CSV con atractores que se suman o restan")
    parser.add_argument("--modelo", choices=[*MODELOS, "logit"], default="autogluon",
                        help="logit para evaluar polos nuevos; lightgbm es casi igual a autogluon y mucho más rápido")
    args = parser.parse_args()

    personas, viajes, celdas = cargar_eod()
    modelo = joblib.load(MODELOS.get(args.modelo, MODELOS["lightgbm"])).usar(por_celda(celdas, RES, args.fecha, args.escenario))
    modelo.solo_logit = args.modelo == "logit"
    censo = pd.read_parquet(POBLACION).rename(columns={f"hogar_{RES}": "celda_hogar"})
    censo["celda_hogar"] = censo["celda_hogar"].astype(str).map({c: i for i, c in enumerate(celdas)}).astype(int)
    censo["tramo"] = tramo(censo["edad"])
    rng = np.random.default_rng(cfg.SEMILLA)  # misma semilla: dos escenarios difieren solo por los atractores
    donante = asignar_donantes(censo, personas[personas["dia"].map(TIPO_DIA) == args.dia], rng)
    salida = simular(modelo, censo, donante, viajes, rng)

    salida["persona"] = censo["persona"].to_numpy()[salida["persona"]]
    for c in ("celda_hogar", "origen", "destino"):
        salida[c] = pd.Categorical.from_codes(salida[c], celdas)
    partes = ["viajes_censo", args.dia, args.fecha, *([args.modelo] if args.modelo != "autogluon" else []),
              *([Path(args.escenario).stem] if args.escenario else []), "ordenado.parquet"]
    archivo = cfg.DATOS / "_".join(partes)
    salida.astype({"Proposito": "category", "segmento": "category", "tipo_dia": "category", "hora": "float32"}).to_parquet(archivo)
    print(f"{archivo}: {len(salida):,} viajes de {len(censo):,} personas")


if __name__ == "__main__":
    main()
