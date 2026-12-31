"""Imputa a cada hogar y persona del Censo el ingreso mensual de la Casen 2017 -> ingresos_censo_ordenado.parquet

Un modelo ordena los hogares por ingreso esperado y cada hogar del Censo copia el ingreso de un hogar de la Casen con
ingreso esperado parecido. Así se conserva la dispersión real: usar la predicción directa la aplana."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from fuentes import ACTIVIDAD, HOGAR, RAMAS, RELACION, cfg, personas_casen, personas_censo

SALIDA = cfg.DATOS / "ingresos_censo_ordenado.parquet"
JEFE, PAREJA, SERVICIO = (RELACION.index(r) for r in ("jefe", "pareja", "servicio"))
OCUPADO = ACTIVIDAD.index("ocupado")
VIVIENDA = ["rural", "tipo", "muros", "techo", "piso", "agua_red", "dormitorios"]
CATEGORICAS = ["tipo", "muros", "techo", "piso", "jefe_rama"]
PARAMETROS = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.6, random_state=cfg.SEMILLA, n_jobs=3, verbose=-1)
VECINOS = 20
PISO = 50_000  # pesos; bajo esto el logaritmo exagera diferencias sin importancia


def rasgos_comuna(censo):
    """Perfil de cada comuna según el Censo: la Casen tiene pocas entrevistas por comuna."""
    adultos = censo[censo["edad"] >= 25]
    return pd.DataFrame({
        "comuna_escolaridad": adultos.groupby("comuna")["escolaridad"].mean(),
        "comuna_universitaria": (adultos["escolaridad"] >= 17).groupby(adultos["comuna"]).mean(),
        "comuna_departamentos": (censo["tipo"] == 1).groupby(censo["comuna"]).mean(),
    })


def rasgos_hogar(personas, llave, comunas):
    """Una fila por hogar. El servicio doméstico puertas adentro no cuenta, igual que en la Casen."""
    p = personas[personas["relacion"] != SERVICIO]
    ocupado = p["actividad"] == OCUPADO
    adulto = p["edad"] >= 18
    x = p.assign(
        ocupado=ocupado, menor=~adulto, mayor=p["edad"] >= 65,
        esc_adulto=p["escolaridad"].where(adulto), esc_ocupado=p["escolaridad"].where(ocupado),
        universitario=(p["escolaridad"] >= 17) & ocupado)
    g = x.groupby(llave, sort=False)
    h = pd.DataFrame({
        "personas": g.size(), "ocupados": g["ocupado"].sum(), "menores": g["menor"].sum(), "mayores": g["mayor"].sum(),
        "esc_max": g["esc_adulto"].max(), "esc_media": g["esc_adulto"].mean(), "esc_ocupados": g["esc_ocupado"].mean(),
        "universitarios": g["universitario"].sum()})
    h = h.join(g[["comuna", *VIVIENDA]].first())
    for nombre, relacion in (("jefe", JEFE), ("pareja", PAREJA)):
        uno = p[p["relacion"] == relacion].drop_duplicates(llave).set_index(llave)
        h = h.join(uno[["edad", "mujer", "escolaridad", "actividad", "rama"]].add_prefix(f"{nombre}_"))
    h["servicio"] = h.index.isin(personas[personas["relacion"] == SERVICIO].set_index(llave).index).astype("int8")
    h = h.join(comunas, on="comuna")
    return h.drop(columns=["comuna", "pareja_mujer", "pareja_rama"]).astype("float32").replace(-1, np.nan)


def modelo_hogar():
    return lgb.LGBMRegressor(**PARAMETROS)


def ajustar(modelo, x, ingreso, factor):
    return modelo.fit(x, np.log(np.maximum(ingreso, PISO)), sample_weight=factor / factor.mean(), categorical_feature=CATEGORICAS)


def prediccion_cruzada(x, ingreso, factor, conglomerado):
    """Predicción de cada hogar con un modelo que no vio ningún hogar de su conglomerado de muestreo."""
    salida = np.empty(len(x))
    for tr, va in GroupKFold(5).split(x, groups=conglomerado):
        salida[va] = ajustar(modelo_hogar(), x.iloc[tr], ingreso[tr], factor[tr]).predict(x.iloc[va])
    return salida


def donante(prediccion, prediccion_casen, factor, rng):
    """Hogar de la Casen que dona su ingreso: uno de los de predicción más cercana, según su factor de expansión."""
    orden = np.argsort(prediccion_casen)
    ordenada, peso = prediccion_casen[orden], factor[orden]
    inicio = np.clip(np.searchsorted(ordenada, prediccion) - VECINOS // 2, 0, len(orden) - VECINOS)
    vecinos = inicio[:, None] + np.arange(VECINOS)
    acumulado = peso[vecinos].cumsum(axis=1)
    elegido = (acumulado < rng.random((len(prediccion), 1)) * acumulado[:, -1:]).sum(axis=1)
    return orden[vecinos[np.arange(len(prediccion)), elegido]]


def rasgos_persona(p):
    return p[["edad", "mujer", "relacion", "escolaridad", "actividad", "rama"]].astype("float32").replace(-1, np.nan)


def modelo_persona(casen):
    """Ingreso esperado de cada persona, para repartir el del hogar entre sus miembros."""
    recibe = casen[(casen["relacion"] != SERVICIO) & (casen["edad"] >= 15)]
    return lgb.LGBMRegressor(objective="tweedie", **PARAMETROS).fit(
        rasgos_persona(recibe), recibe["ingreso"], sample_weight=recibe["factor"], categorical_feature=["relacion", "rama"])


def cargar_casen(comunas):
    casen = personas_casen()
    x = rasgos_hogar(casen, "hogar", comunas)
    h = casen.drop_duplicates("hogar").set_index("hogar").loc[x.index]
    return casen, x, h


def main():
    rng = np.random.default_rng(cfg.SEMILLA)
    censo = personas_censo()
    censo["hogar"] = censo.groupby(HOGAR, sort=False).ngroup()
    comunas = rasgos_comuna(censo)
    casen, x, h = cargar_casen(comunas)
    ingreso, factor = h["ingreso_hogar"].to_numpy(float), h["factor"].to_numpy(float)

    cruzada = prediccion_cruzada(x, ingreso, factor, h["conglomerado"])
    modelo = ajustar(modelo_hogar(), x, ingreso, factor)
    xc = rasgos_hogar(censo, "hogar", comunas)
    ingreso_hogar = pd.Series(ingreso[donante(modelo.predict(xc), cruzada, factor, rng)], xc.index)

    censo["ingreso_hogar"] = censo["hogar"].map(ingreso_hogar)
    parte = np.where((censo["edad"] >= 15) & (censo["relacion"] != SERVICIO),
                     modelo_persona(casen).predict(rasgos_persona(censo)), 0)
    total = pd.Series(parte).groupby(censo["hogar"].to_numpy()).transform("sum").to_numpy()
    miembros = (censo["relacion"] == RELACION.index("jefe")).to_numpy()
    parte = np.where(total > 0, parte / np.where(total > 0, total, 1), miembros)  # hogar solo de menores: al jefe
    censo["ingreso"] = censo["ingreso_hogar"] * parte
    # El ingreso de quien trabaja puertas adentro no es parte del ingreso del hogar y no se imputa
    censo.loc[censo["relacion"] == SERVICIO, "ingreso"] = np.nan
    censo.to_parquet(SALIDA)
    print(f"{SALIDA}: {len(censo):,} personas, {len(xc):,} hogares")


if __name__ == "__main__":
    main()
