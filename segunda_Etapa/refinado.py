"""Logit refinado: LightGBM corrige la utilidad del logit con interacciones entre persona, hora y celda candidata.

Se entrena por entropía cruzada entre el destino real y candidatas sorteadas con el propio logit. Así la corrección f_ij
es el logaritmo de cuánto más probable es j que según el logit, y basta evaluarla en unas pocas candidatas."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from modelo import Destinos, distancias

CANDIDATAS = 40  # por viaje al entrenar
SORTEO = 12      # por viaje al generar; con 40 el resultado no cambia
PERSONA = ["edad", "mujer", "num_personas", "quintil", "hora"]
CODIGOS = ["segmento", "estudios", "actividad", "relacion", "tipo_dia"]
PARAMETROS = dict(learning_rate=0.05, num_leaves=31, min_child_samples=200, min_sum_hessian_in_leaf=5, lambda_l2=20,
                  feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4)


def softmax_por_viaje(n):
    def objetivo(f, datos):
        f = f.reshape(-1, n)
        p = np.exp(f - f.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        y = datos.get_label().reshape(-1, n)
        return (p - y).ravel(), (p * (1 - p)).ravel()
    return objetivo


class Refinado:
    def __init__(self, celdas, atractores, ingreso, rondas=300):
        self.logit = Destinos(celdas, atractores)
        self.D, self.K, self.rondas = distancias(celdas).astype("float32"), len(celdas), rondas
        self.celda = np.column_stack([np.log1p(atractores.to_numpy()), np.log(ingreso)]).astype("float32")
        self.nombres = ["log_p", "km_origen", "km_hogar", "es_origen", "es_hogar", "frecuencia", "popularidad_quintil",
                        *atractores.columns, "ingreso_celda", *PERSONA, *CODIGOS]

    def usar(self, atractores):
        self.logit.usar(atractores)
        self.celda[:, :-1] = np.log1p(atractores.to_numpy())
        return self

    def historia(self, v):
        od = np.zeros((self.K, self.K), "float32")
        np.add.at(od, (v["origen"], v["destino"]), 1)
        q = np.zeros((5, self.K), "float32")
        np.add.at(q, (v["quintil"].astype(int), v["destino"]), 1)
        q += 0.5
        base = q.sum(0) / q.sum()
        return od / (od.sum(1, keepdims=True) + 5), np.log(q / q.sum(1, keepdims=True) / base)

    def persona(self, v):
        x = v[PERSONA].astype("float32")
        for c in CODIGOS:
            x[c] = pd.Categorical(v[c], self.niveles[c]).codes
        return x.to_numpy("float32")

    def pares(self, v, persona, j, logp, historia):
        n, m = j.shape
        o, h = v["origen"].to_numpy()[:, None], v["celda_hogar"].to_numpy()[:, None]
        q = v["quintil"].to_numpy(int)[:, None]
        cols = [np.take_along_axis(logp, j, 1), self.D[o, j], self.D[h, j], o == j, h == j, historia[0][o, j], historia[1][q, j]]
        return np.column_stack([np.stack(cols, -1).reshape(n * m, -1).astype("float32"),
                                self.celda[j.ravel()], np.repeat(persona, m, 0)])

    def logp(self, v):
        return np.log(self.logit.proba(v["segmento"].to_numpy(), v["origen"].to_numpy(), v["celda_hogar"].to_numpy()) + 1e-12)

    def ajustar(self, v, visibles=None):
        """visibles: máscara de celdas elegibles, para validar con celdas que el modelo no vio."""
        rng = np.random.default_rng(0)
        self.niveles = {c: sorted(v[c].dropna().unique()) for c in CODIGOS}
        args = lambda d: (d["segmento"].to_numpy(), d["origen"], d["celda_hogar"], d["destino"])
        X, pliegue = [], []
        for k, (tr, va) in enumerate(GroupKFold(5).split(v, groups=v["Hogar"])):  # lo que ve de cada viaje sale de otros hogares
            self.logit.ajustar(*args(v.iloc[tr]), visibles)
            d = v.iloc[va]
            logp, historia = self.logp(d), self.historia(v.iloc[tr])
            if visibles is not None:
                logp[:, ~visibles] = -30
            j = sortear_candidatas(logp, CANDIDATAS, rng)
            j = np.column_stack([d["destino"].to_numpy(), j])
            X.append(self.pares(d, self.persona(d), j, logp, historia))
            pliegue.append(np.full(len(X[-1]), k))
        X = np.concatenate(X)
        y = np.zeros(len(X))
        y[::CANDIDATAS + 1] = 1
        self.arboles = self.corrector(X, y, np.concatenate(pliegue))
        self.logit.ajustar(*args(v), visibles)
        self.h = self.historia(v)
        return self

    def corrector(self, X, y, pliegue):
        categoricas = [self.nombres.index(c) for c in ("segmento", "actividad")]
        datos = lgb.Dataset(X, y, feature_name=self.nombres, categorical_feature=categoricas)
        return lgb.train({**PARAMETROS, "objective": softmax_por_viaje(CANDIDATAS + 1)}, datos, self.rondas)

    def proba(self, v):
        P = np.empty((len(v), self.K), "float32")
        todas = np.arange(self.K)
        for k in range(0, len(v), 1000):
            d = v.iloc[k:k + 1000]
            logp = self.logp(d)
            f = self.arboles.predict(self.pares(d, self.persona(d), np.tile(todas, (len(d), 1)), logp, self.h))
            z = logp + f.reshape(len(d), -1)
            z = np.exp(z - z.max(1, keepdims=True))
            P[k:k + 1000] = z / z.sum(1, keepdims=True)
        return P


    solo_logit = False  # sin la corrección, que subestima los polos nuevos

    def sortear(self, v, semilla):
        """Un destino por viaje: candidatas sorteadas con el logit y elección entre ellas según la corrección.

        Los números aleatorios dependen solo de la semilla, así dos escenarios difieren por sus atractores."""
        j = self.logit.sortear(v["segmento"].to_numpy(), v["origen"].to_numpy(), v["celda_hogar"].to_numpy(), semilla,
                               1 if self.solo_logit else SORTEO)
        if self.solo_logit:
            return j[:, 0]
        azar = np.random.default_rng(semilla).gumbel(size=j.shape)
        f = self.arboles.predict(self.pares(v, self.persona(v), j, self.logp(v), self.h)).reshape(j.shape)
        return j[np.arange(len(j)), (f + azar).argmax(1)]


def sortear_candidatas(logp, n, rng):
    acum = np.exp(logp).cumsum(1)
    u = rng.random((len(logp), n)) * acum[:, -1:]
    return np.stack([np.searchsorted(a, b) for a, b in zip(acum, u)]).clip(max=logp.shape[1] - 1)
