"""Logit refinado con AutoGluon en lugar de LightGBM.

AutoGluon clasifica cada par (viaje, candidata) como elegido o no. Como las candidatas se sortean con el logit, el
log-odds de esa probabilidad es la corrección f_ij, salvo una constante que no altera la elección."""
import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor

from refinado import Refinado

# Los LightGBM de AutoGluon aportan poco y multiplican por seis el tiempo de generación
MODELOS = {"XGB": {}, "NN_TORCH": {}, "FASTAI": {}}


def tabla(X, nombres):
    categoricas = ["segmento", "actividad"]
    return pd.DataFrame(X, columns=nombres).astype(dict.fromkeys(categoricas, "int16")).astype(
        dict.fromkeys(categoricas, "category"))


class Corrector:
    """Guarda solo la ruta del predictor; lo carga en memoria la primera vez que se usa."""

    def __init__(self, ruta, nombres):
        self.ruta, self.nombres, self.predictor = ruta, nombres, None

    def __getstate__(self):
        return {**self.__dict__, "predictor": None}

    def predict(self, X):
        if self.predictor is None:
            self.predictor = TabularPredictor.load(self.ruta)
            self.predictor.persist()
        p = self.predictor.predict_proba(tabla(X, self.nombres), as_multiclass=False).to_numpy("float64").clip(1e-9, 1 - 1e-9)
        return np.log(p / (1 - p))


class RefinadoAutoGluon(Refinado):
    def __init__(self, *args, ruta, segundos=2 * 3600):
        super().__init__(*args)
        self.ruta, self.segundos = str(ruta), segundos

    def corrector(self, X, y, pliegue):
        datos = tabla(X, self.nombres).assign(elegida=y.astype(int), pliegue=pliegue)
        TabularPredictor("elegida", path=self.ruta, eval_metric="log_loss", problem_type="binary", groups="pliegue").fit(
            datos, hyperparameters=MODELOS, time_limit=self.segundos, num_stack_levels=0, dynamic_stacking=False,
            num_gpus=1, ag_args_fit={"num_gpus": 1})
        return Corrector(self.ruta, self.nombres)
