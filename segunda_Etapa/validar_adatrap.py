"""Valida la base ampliada con ADATRAP (viajes con tarjeta Bip!, no usados en ningún ajuste): python validar_adatrap.py [habil|no_habil]

ADATRAP solo ve transporte público pagado y la base no trae modo. Cada viaje de la base se pesa por su probabilidad de
hacerse en bus o Metro, estimada con la EOD."""
import sys
from io import StringIO
from pathlib import Path

import h3
import lightgbm as lgb
import numpy as np
import pandas as pd
from pyproj import Transformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from comun import cfg, generar_datos
from modelo import distancias
from poblacion import SALIDA as POBLACION
from simular import FECHA_CENSO, RES, cargar_eod
from validar_modelo import cpc, matriz

ADATRAP = cfg.RAIZ / "DATOS/ADATRAP"
FINES_DE_SEMANA = ["2018-05-19", "2018-05-20", "2019-05-18", "2019-05-19"]
MODELOS = {"AutoGluon": "", "LightGBM": "_lightgbm", "logit": "_logit"}
NUMERICAS = ["km", "km_hogar_destino", "hora", "edad", "mujer", "quintil", "num_personas", "metro_origen", "metro_destino"]
CATEGORICAS = {"Proposito": None, "estudios": None, "actividad": None}
PUNTA = (6, 9)  # llegadas de la mañana: trabajo y estudio


def zonas_a_celdas(celdas):
    """Reparte cada zona 777 entre celdas H3 según las subidas y bajadas de sus paradas."""
    p = pd.read_excel(next(ADATRAP.glob("zona777/**/DIC_777.xlsx")), sheet_name="DIC_777")
    lon, lat = Transformer.from_crs("EPSG:32719", "EPSG:4326", always_xy=True).transform(p["x"], p["y"])
    p["celda"] = [h3.latlng_to_cell(a, b, RES) for a, b in zip(lat, lon)]
    p["celda"] = p["celda"].map({c: i for i, c in enumerate(celdas)})
    p["zona"] = pd.to_numeric(p["diseno_777"], errors="coerce")
    p = p.dropna(subset=["zona", "celda"])
    p["peso"] = p.iloc[:, 1:3].fillna(0).sum(axis=1) + 1
    W = np.zeros((1000, len(celdas)))
    np.add.at(W, (p["zona"].astype(int), p["celda"].astype(int)), p["peso"])
    return W / np.maximum(W.sum(1, keepdims=True), 1e-9)


def adatrap_laboral(anio, W):
    """Matriz OD de un día laboral promedio de abril: día completo y punta mañana."""
    texto = next(ADATRAP.glob(f"od{anio}/*/*MatrizODviajes_zona*777*.csv")).read_text(encoding="latin1").replace(";", "|")
    m = pd.read_csv(StringIO(texto), sep="|", decimal=",", usecols=[0, 1, 2, 3])
    m.columns = ["o", "d", "hora", "viajes"]
    return en_celdas(m.assign(hora=m["hora"].str[:2].astype(int)), W)


def adatrap_dia(fecha, W):
    c = ["diseno777subida", "diseno777bajada", "tiemposubida", "factorexpansion"]
    m = pd.read_parquet(ADATRAP / f"drive_{fecha}_0.parquet", columns=c).set_axis(["o", "d", "hora", "viajes"], axis=1)
    return en_celdas(m.assign(hora=pd.to_datetime(m["hora"]).dt.hour), W)


def en_celdas(m, W):
    m = m.dropna()
    salida = []
    for f in (np.ones(len(m), bool), m["hora"].between(PUNTA[0], PUNTA[1] - 1)):
        Z = np.zeros((1000, 1000))
        np.add.at(Z, (m["o"][f].astype(int), m["d"][f].astype(int)), m["viajes"][f])
        salida.append(W.T @ Z @ W)
    return salida


def variables(v, D, metro):
    o, d, h = (v[c].to_numpy() for c in ("origen", "destino", "celda_hogar"))
    x = v[["hora", "edad", "mujer", "quintil", "num_personas"]].astype("float32")
    x["km"], x["km_hogar_destino"], x["metro_origen"], x["metro_destino"] = D[o, d], D[h, d], metro[o], metro[d]
    for c, niveles in CATEGORICAS.items():
        x[c] = pd.Categorical(v[c].astype(object), niveles).codes
    return x[[*NUMERICAS, *CATEGORICAS]]


def modelo_modo(viajes, D, metro):
    """Probabilidad de que un viaje use bus de Transantiago o Metro, con variables que la base tiene."""
    modo = generar_datos.leer_viajes().set_index("Viaje")["ModoAgregado"].reindex(viajes["Viaje"]).astype(str)
    y = modo.str.contains("Bus TS|Metro").to_numpy()
    for c in CATEGORICAS:
        CATEGORICAS[c] = sorted(viajes[c].dropna().unique())
    X, w = variables(viajes, D, metro), viajes["factor"].to_numpy()
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=100, n_jobs=4, verbose=-1,
                           random_state=cfg.SEMILLA)
    p = cross_val_predict(m, X, y, groups=viajes["Hogar"], cv=GroupKFold(5), method="predict_proba")[:, 1]
    print(f"Modelo de modo: AUC {roc_auc_score(y, p):.3f} en hogares no vistos; transporte público {np.average(y, weights=w):.1%} "
          f"real, {np.average(p, weights=w):.1%} predicho")
    return m.fit(X, y, sample_weight=w / w.mean()), y


def main():
    dia = sys.argv[1] if len(sys.argv) > 1 else "habil"
    _, viajes, celdas = cargar_eod()
    K, D = len(celdas), distancias(celdas)
    estaciones = pd.read_csv(cfg.DATOS / "atractores_ordenado.csv")
    estaciones = estaciones[estaciones["categoria"].str.contains("metro") & ~(estaciones["desde"].fillna("") > FECHA_CENSO)]
    centro = np.array([h3.cell_to_latlng(c) for c in celdas])
    km = np.array([93.0, 111.0])  # km por grado de longitud y latitud en Santiago
    e = estaciones[["lat", "lon"]].to_numpy()
    metro = np.sqrt((((centro[:, None] - e[None]) * km[::-1]) ** 2).sum(-1)).min(1)

    modo, publico = modelo_modo(viajes, D, metro)
    W = zonas_a_celdas(celdas)
    servidas = W.sum(0) > 0
    if dia == "habil":
        referencia, otra = adatrap_laboral(2017, W), {"ADATRAP 2012": adatrap_laboral(2012, W)}
    else:
        dias = {f: adatrap_dia(f, W) for f in FINES_DE_SEMANA}
        referencia, r19 = ([sum(dias[f][k] for f in fs) for k in (0, 1)] for fs in (FINES_DE_SEMANA[:2], FINES_DE_SEMANA[2:]))
        otra = {"ADATRAP 2019": r19}

    def matrices(v, peso):
        o, d, h = v["origen"].to_numpy(), v["destino"].to_numpy(), v["hora"].to_numpy()
        ok = servidas[o] & servidas[d]
        return [matriz(o[f], d[f], K, peso[f]) for f in (ok, ok & (h >= PUNTA[0]) & (h < PUNTA[1]))]

    eod = viajes["dia"].isin(cfg.TIPOS_DIA[dia]).to_numpy()
    fuentes = {**otra, "EOD 2012, bus y Metro": matrices(viajes[eod & publico], viajes["factor"][eod & publico].to_numpy()),
               "EOD 2012, todos los modos": matrices(viajes[eod], viajes["factor"][eod].to_numpy())}
    persona = pd.read_parquet(POBLACION, columns=["persona", "edad", "mujer", "quintil", "num_personas", "estudios", "actividad"])
    persona = persona.set_index("persona")
    for nombre, sufijo in MODELOS.items():
        archivo = cfg.DATOS / f"viajes_censo_{dia}_{FECHA_CENSO}{sufijo}_ordenado.parquet"
        if not archivo.exists():
            continue
        v = pd.read_parquet(archivo, columns=["persona", "Proposito", "hora", "celda_hogar", "origen", "destino"])
        for c in ("celda_hogar", "origen", "destino"):
            v[c] = pd.Series(v[c].cat.categories).map({c: i for i, c in enumerate(celdas)}).to_numpy()[v[c].cat.codes]
        p = np.concatenate([modo.predict_proba(variables(b.join(persona, on="persona"), D, metro))[:, 1]
                            for b in (v.iloc[k:k + 2_000_000] for k in range(0, len(v), 2_000_000))])
        fuentes[f"Censo, {nombre}"] = matrices(v, p)
        if nombre == "LightGBM":
            fuentes["Censo, LightGBM, todos los modos"] = matrices(v, np.ones(len(v)))
    ultimo = [f for f in fuentes if f.startswith("Censo") and "todos" not in f][0]
    # Mismas salidas y llegadas por celda, pero sin relación entre origen y destino
    fuentes["Censo sin estructura OD"] = [np.outer(m.sum(1), m.sum(0)) / m.sum() for m in fuentes[ultimo]]

    madres = pd.factorize(pd.Series([h3.cell_to_parent(c, RES - 1) for c in celdas]))[0]
    A = np.eye(madres.max() + 1)[madres]
    for k, parte in enumerate(("Día completo", f"Punta mañana ({PUNTA[0]} a {PUNTA[1]} h)")):
        r = referencia[k]
        filas = {"ADATRAP (referencia)": {"viajes (miles)": r.sum() / 1e3 / (1 if dia == "habil" else 2),
                                         "km medio": (r * D).sum() / r.sum()}}
        for nombre, (m) in ((n, f[k]) for n, f in fuentes.items()):
            filas[nombre] = {
                "viajes (miles)": m.sum() / 1e3 / (2 if nombre == "ADATRAP 2019" else 1), "km medio": (m * D).sum() / m.sum(),
                "CPC H3-7": cpc(m, r), "CPC H3-6": cpc(A.T @ m @ A, A.T @ r @ A),
                "corr. salidas": np.corrcoef(m.sum(1)[servidas], r.sum(1)[servidas])[0, 1],
                "corr. llegadas": np.corrcoef(m.sum(0)[servidas], r.sum(0)[servidas])[0, 1]}
        tabla = pd.DataFrame(filas).T.round(3)
        print(f"\n{parte}, {servidas.sum()} celdas con paradas\n{tabla.to_string()}")
        tabla.to_csv(Path(__file__).parent / f"resultados/adatrap_{dia}_{'dia' if k == 0 else 'punta'}.csv")


if __name__ == "__main__":
    main()
