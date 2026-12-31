"""Cuánto rinde fuera de muestra la imputación de la memoria original, replicada en su forma esencial.

Random Forest sobre personas con sus variables en tramos, sumado por hogar (MII_1Variablescomunes.py, MII_3Imp_RF.py).
Se omite su separación en cuatro grupos de comunas."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from fuentes import leer_personas, personas_casen, personas_censo
from ingresos import SERVICIO, cargar_casen, prediccion_cruzada, rasgos_comuna

# Grupo de rama que MII_1 da a cada letra del Censo y a cada código de la Casen
GRUPO_LETRA = dict(zip("ABCDEFGIHJKLOPQSTUMN", [1, 3, 5, 1, 1, 3, 1, 2, 2, 2, 1, 3, 3, 3, 1, 3, 1, 1, 4, 4]))
GRUPO_CASEN = {1: 1, 4: 1, 6: 1, 9: 1, 13: 1, 15: 1, 16: 1, 7: 2, 8: 2, 2: 3, 5: 3, 10: 3, 11: 3, 12: 3, 14: 3, 17: 4, 3: 5}
CODIGO_CORRECTO = dict(zip("ABCDEFGHIJKLMNOPQRST", [1, 3, 4, 5, 5, 6, 7, 9, 8, 9, 10, 11, 11, 11, 12, 13, 14, 15, 15, 16]))


def variables_originales(p):
    x = pd.DataFrame({
        "edad": pd.cut(p["edad"], [-1, 17, 26, 55, 73, 200], labels=False), "mujer": p["mujer"],
        "educacion": pd.cut(p["escolaridad"].fillna(0), [-1, 8, 16, 30], labels=False),
        "rama": p["rama"].where(p["actividad"] == 0, 99), "comuna": p["comuna"],
        **{c: p[c].fillna(0) for c in ("tipo", "muros", "piso", "techo", "dormitorios")}})
    for i in range(5):
        x[f"edad_{i}"] = (x["edad"] == i).groupby(p["hogar"]).transform("sum")
    x["hombres"] = (1 - p["mujer"]).groupby(p["hogar"]).transform("mean")
    return x.to_numpy(float)


def r2(real, predicho, peso):
    error = np.average((real - predicho) ** 2, weights=peso)
    return 1 - error / np.average((real - np.average(real, weights=peso)) ** 2, weights=peso)


def main():
    casen, rasgos, h = cargar_casen(rasgos_comuna(personas_censo()))
    real, peso = h["ingreso_hogar"].to_numpy(float), h["factor"].to_numpy(float)
    p = casen[casen["relacion"] != SERVICIO].reset_index(drop=True)
    x, y = variables_originales(p), p["ingreso"].to_numpy()

    def ajustar(filas):
        escala = StandardScaler().fit(x[filas])
        return escala, RandomForestRegressor(100, n_jobs=4, random_state=0).fit(escala.transform(x[filas]), y[filas])

    escala, bosque = ajustar(np.arange(len(p)))
    persona = {"evaluado en los mismos datos (como la memoria)": bosque.predict(escala.transform(x))}
    fuera, sin_escalar = np.empty(len(p)), np.empty(len(p))
    for tr, va in GroupKFold(5).split(x, groups=p["conglomerado"]):
        escala, bosque = ajustar(tr)
        fuera[va], sin_escalar[va] = bosque.predict(escala.transform(x[va])), bosque.predict(x[va])
    persona |= {"en hogares no vistos": fuera, "en hogares no vistos, sin escalar (como imputa el Censo)": sin_escalar}

    por_hogar = {k: pd.Series(v).groupby(p["hogar"]).sum().loc[h.index].to_numpy() for k, v in persona.items()}
    filas = {f"original, {k}": v for k, v in por_hogar.items()}
    filas["este modelo, en hogares no vistos"] = np.exp(prediccion_cruzada(rasgos, real, peso, h["conglomerado"]))
    print(pd.DataFrame({k: {
        "R2 pesos": r2(real, v, peso), "R2 log": r2(np.log(np.maximum(real, 5e4)), np.log(np.maximum(v, 5e4)), peso),
        "corr. de orden": pd.Series(real).corr(pd.Series(v), method="spearman"),
        "media (miles)": np.average(v, weights=peso) / 1e3} for k, v in filas.items()}).T.round(3).to_string())
    print(f"media real (miles): {np.average(real, weights=peso) / 1e3:.0f}")

    rama = leer_personas()["P18"].str.strip()
    rama = rama[rama.isin(list(CODIGO_CORRECTO))]
    distinta = rama.map(GRUPO_LETRA).fillna(9) != rama.map(CODIGO_CORRECTO).map(GRUPO_CASEN)
    print(f"ocupados del Censo cuya rama queda en un grupo distinto al que tendría en la Casen: {distinta.mean():.0%}")


if __name__ == "__main__":
    main()
