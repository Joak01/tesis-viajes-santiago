"""AutoGluon contra el modelo refinado, con las variables que el Censo tiene y los mismos hogares de prueba (~45 min)."""
import tempfile
from pathlib import Path

import h3
import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor
from sklearn.model_selection import GroupShuffleSplit

from atractores import por_celda
from comun import cfg
from modelo import distancias
from refinado import Refinado
from simular import FECHA_EOD, RES, cargar_eod, ingreso_celdas
from validar_modelo import notas

DEL_VIAJE = ["segmento", "Proposito", "hora", "tipo_dia", "edad", "mujer", "estudios", "actividad", "relacion", "quintil",
             "num_personas"]


def main():
    personas, viajes, celdas = cargar_eod()
    atractores, ingreso = por_celda(celdas, RES, FECHA_EOD), ingreso_celdas(celdas)
    centro, D = np.array([h3.cell_to_latlng(c) for c in celdas]), distancias(celdas)
    _, prueba = next(GroupShuffleSplit(1, test_size=0.3, random_state=cfg.SEMILLA).split(personas, groups=personas["Hogar"]))
    libres = viajes[viajes["segmento"].notna()]
    en_prueba = libres["Hogar"].isin(set(personas["Hogar"].iloc[prueba]))
    entrena, prueba = (libres[f].reset_index(drop=True) for f in (~en_prueba, en_prueba))

    def tabla(v):
        x = v[DEL_VIAJE].copy()
        for lugar in ("origen", "celda_hogar"):
            x[lugar] = v[lugar].map(lambda i: celdas[i])
            x[f"{lugar}_lat"], x[f"{lugar}_lon"] = centro[v[lugar]].T
        return x.assign(ingreso_celda=ingreso[v["celda_hogar"]], km_hogar=D[v["origen"], v["celda_hogar"]])

    # Los bosques se excluyen por memoria, igual que en la primera etapa
    predictor = TabularPredictor("destino", path=tempfile.mkdtemp(), eval_metric="log_loss", problem_type="multiclass").fit(
        tabla(entrena).assign(destino=entrena["destino"]), time_limit=2400, presets="good_quality", dynamic_stacking=False,
        num_bag_folds=4, num_stack_levels=0, excluded_model_types=["CAT", "RF", "XT", "KNN"], num_gpus=1,
        ag_args_fit={"num_gpus": 1})
    proba = predictor.predict_proba(tabla(prueba))
    P = np.zeros((len(prueba), len(celdas)), "float32")
    P[:, proba.columns.astype(int)] = proba.to_numpy()

    real = prueba["destino"].to_numpy()
    refinado = Refinado(celdas, atractores, ingreso).ajustar(entrena)
    resultado = pd.DataFrame({"AutoGluon": notas(P, real), "logit": notas(np.exp(refinado.logp(prueba)), real),
                              "refinado": notas(refinado.proba(prueba), real)}).T.round(3)
    resultado.to_csv(Path(__file__).parent / "resultados/comparacion_modelos.csv")
    print(resultado.to_string())


if __name__ == "__main__":
    main()
