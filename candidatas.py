"""Modelo de elección: puntúa cada par (viaje, celda candidata) en vez de elegir entre clases fijas."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold

import config as cfg
from datos import a_codigos, coordenadas
from modelos import optimizar

ANCLAS = ["origen", "hogar", "actividad", "estudios"]
AZAR = 10      # candidatas al azar por viaje, además de las anclas y el destino real
LOTE = 2000    # viajes por lote al predecir


class Rasgos:
    """Variables de cada par (viaje, candidata). `viajes` y `celdas` son posiciones, no etiquetas."""

    def __init__(self, X, clases):
        self.n_clases = len(clases)
        indice = {c: i for i, c in enumerate(clases)}
        self.xy = coordenadas(pd.Series(clases)).to_numpy()
        columnas = {a: next(c for c in X if c.startswith(f"h3_{a}_")) for a in ANCLAS}
        self.xy_ancla = {a: coordenadas(X[c]).to_numpy() for a, c in columnas.items()}
        self.ancla = {a: X[c].astype(str).map(indice).fillna(-1).to_numpy(int) for a, c in columnas.items()}
        self.origen = X[columnas["origen"]].cat.codes.to_numpy()
        self.persona = a_codigos(X[[c for c in X if "h3_" not in c]])
        self.nombres = [f"{t}_{a}" for a in ANCLAS for t in ("es", "km")]
        self.nombres += ["popularidad", "frecuencia_desde_origen", "x", "y", *self.persona]
        self.persona = self.persona.to_numpy()

    def historia(self, viajes, destino):
        """Matriz OD de esos viajes; de ella salen la popularidad y la frecuencia desde el origen."""
        od = np.zeros((self.origen.max() + 1, self.n_clases))
        np.add.at(od, (self.origen[viajes], destino[viajes]), 1)
        return od

    def __call__(self, viajes, celdas, od):
        cols = []
        for a in ANCLAS:
            cols.append(self.ancla[a][viajes] == celdas)
            cols.append(np.hypot(*(self.xy_ancla[a][viajes] - self.xy[celdas]).T))
        origen = self.origen[viajes]
        cols.append((od.sum(0) / od.sum())[celdas])
        cols.append(od[origen, celdas] / np.maximum(od.sum(1), 1)[origen])
        return np.column_stack([*cols, self.xy[celdas], self.persona[viajes]]).astype("float32")

    def muestra(self, viajes, destino, rng):
        """Pares de entrenamiento. La historia de cada viaje sale de otros pliegues, para que no se cuente a sí mismo."""
        X, y, peso = [], [], []
        for otros, propios in KFold(5, shuffle=True, random_state=cfg.SEMILLA).split(viajes):
            od, v = self.historia(viajes[otros], destino), viajes[propios]
            fijas = np.zeros((len(v), self.n_clases), bool)
            for a in ANCLAS:
                hay = self.ancla[a][v] >= 0
                fijas[np.flatnonzero(hay), self.ancla[a][v][hay]] = True
            fijas[np.arange(len(v)), destino[v]] = True
            azar = ~fijas & (rng.random(fijas.shape) < AZAR / self.n_clases)
            i, celdas = np.nonzero(fijas | azar)
            X.append(self(v[i], celdas, od))
            y.append(destino[v[i]] == celdas)
            peso.append(np.where(azar[i, celdas], self.n_clases / AZAR, 1.0))
        return np.vstack(X), np.concatenate(y), np.concatenate(peso)


def candidatas(X, y, train, val, test, n_trials=20):
    clases = np.array(sorted(y.unique()))
    destino = np.searchsorted(clases, y.to_numpy(dtype=str))
    rasgos = Rasgos(X, clases)
    train, val, test = (np.asarray(f) for f in (train, val, test))  # el índice de X es 0..n-1

    def ajustar(params, muestra):
        return lgb.LGBMClassifier(
            **params, min_child_weight=20, subsample_freq=1, n_jobs=-1, random_state=cfg.SEMILLA, verbose=-1,
        ).fit(muestra[0], muestra[1], sample_weight=muestra[2])

    def predecir(modelo, viajes, od):
        proba = np.empty((len(viajes), len(clases)), "float32")
        for k in range(0, len(viajes), LOTE):
            v = viajes[k:k + LOTE]
            pares = rasgos(np.repeat(v, len(clases)), np.tile(np.arange(len(clases)), len(v)), od)
            proba[k:k + LOTE] = modelo.booster_.predict(pares).reshape(len(v), -1)
        return proba / proba.sum(1, keepdims=True)

    muestra = rasgos.muestra(train, destino, np.random.default_rng(cfg.SEMILLA))
    od = rasgos.historia(train, destino)

    def objetivo(t):
        params = dict(
            n_estimators=t.suggest_int("n_estimators", 100, 500, step=50),
            learning_rate=t.suggest_float("learning_rate", 0.02, 0.15, log=True),
            num_leaves=t.suggest_int("num_leaves", 31, 255),
            min_child_samples=t.suggest_int("min_child_samples", 20, 200),
            reg_lambda=t.suggest_float("reg_lambda", 1.0, 50.0, log=True),
            colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
            subsample=t.suggest_float("subsample", 0.5, 1.0),
        )
        return accuracy_score(destino[val], predecir(ajustar(params, muestra), val, od).argmax(1))

    params = optimizar(objetivo, n_trials)
    todo_train = np.concatenate([train, val])
    modelo = ajustar(params, rasgos.muestra(todo_train, destino, np.random.default_rng(cfg.SEMILLA)))
    return dict(
        proba=predecir(modelo, test, rasgos.historia(todo_train, destino)),
        clases=clases,
        info=params,
        importancia=pd.Series(modelo.booster_.feature_importance("gain"), index=rasgos.nombres),
    )
