"""Clasificadores de celda destino. Cada uno: f(X, y, train, val, test, ...) -> dict con
proba (test x clases), clases, info y, si aplica, importancia y curvas."""
import shutil

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import torch
from autogluon.tabular import TabularPredictor
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch import nn

import config as cfg
from datos import a_codigos

optuna.logging.set_verbosity(optuna.logging.WARNING)

LIMITE_OPTUNA = 2 * 3600  # segundos
FRAC_BUSQUEDA = 0.20      # del train; solo para buscar hiperparámetros en LightGBM y MLP


def optimizar(objetivo, n_trials):
    estudio = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=cfg.SEMILLA),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
    )
    estudio.optimize(objetivo, n_trials=n_trials, timeout=LIMITE_OPTUNA)
    return estudio.best_params


def submuestra(train, y):
    return train_test_split(train, train_size=FRAC_BUSQUEDA, stratify=y[train], random_state=cfg.SEMILLA)[0]


def random_forest(X, y, train, val, test, n_trials=15):
    X = a_codigos(X)
    fijos = dict(n_jobs=-1, random_state=cfg.SEMILLA)

    def objetivo(t):
        rf = RandomForestClassifier(
            n_estimators=t.suggest_int("n_estimators", 10, 50),
            max_depth=t.suggest_int("max_depth", 10, 50),
            min_samples_split=t.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 10),
            max_features=t.suggest_categorical("max_features", ["sqrt", "log2"]),
            max_samples=t.suggest_float("max_samples", 0.5, 1.0),
            **fijos,
        ).fit(X.loc[train], y[train])
        return accuracy_score(y[val], rf.predict(X.loc[val]))

    params = optimizar(objetivo, n_trials)
    todo_train = train.union(val)
    rf = RandomForestClassifier(**params, **fijos).fit(X.loc[todo_train], y[todo_train])
    return dict(
        proba=rf.predict_proba(X.loc[test]),
        clases=rf.classes_,
        info=params,
        importancia=pd.Series(rf.feature_importances_, index=X.columns),
    )


def lightgbm(X, y, train, val, test, n_trials=30):
    fijos = dict(objective="multiclass", metric="multi_logloss", n_estimators=2000,
                 n_jobs=-1, random_state=cfg.SEMILLA, verbose=-1)

    def ajustar(params, filas):
        curvas = {}
        modelo = lgb.LGBMClassifier(**{**fijos, **params}).fit(
            X.loc[filas], y[filas],
            eval_set=[(X.loc[filas], y[filas]), (X.loc[val], y[val])], eval_names=["train", "val"],
            callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False),
                       lgb.record_evaluation(curvas)],
        )
        return modelo, curvas

    busqueda = submuestra(train, y)

    def objetivo(t):
        params = dict(
            learning_rate=t.suggest_float("learning_rate", 0.01, 0.15, log=True),
            num_leaves=t.suggest_int("num_leaves", 31, 255),
            max_depth=t.suggest_int("max_depth", 5, 15),
            min_child_samples=t.suggest_int("min_child_samples", 10, 100),
            reg_alpha=t.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            reg_lambda=t.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
            subsample=t.suggest_float("subsample", 0.5, 1.0),
            subsample_freq=t.suggest_int("subsample_freq", 1, 7),
            min_split_gain=t.suggest_float("min_split_gain", 0.0, 1.0),
        )
        return accuracy_score(y[val], ajustar(params, busqueda)[0].predict(X.loc[val]))

    params = optimizar(objetivo, n_trials)
    sonda, curvas = ajustar(params, train)
    params["n_estimators"] = sonda.best_iteration_
    todo_train = train.union(val)
    modelo = lgb.LGBMClassifier(**{**fijos, **params}).fit(X.loc[todo_train], y[todo_train])
    return dict(
        proba=modelo.predict_proba(X.loc[test]),
        clases=modelo.classes_,
        info=params,
        importancia=pd.Series(modelo.booster_.feature_importance("gain"), index=X.columns),
        curvas=pd.DataFrame({k: v["multi_logloss"] for k, v in curvas.items()}),
    )


def mlp(X, y, train, val, test, n_trials=100):
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.SEMILLA)
    codificador = LabelEncoder().fit(y)
    codigos = a_codigos(X)
    escalador = StandardScaler().fit(codigos.loc[train])

    def tensores(filas):
        return (torch.tensor(np.nan_to_num(escalador.transform(codigos.loc[filas])), dtype=torch.float32, device=dispositivo),
                torch.tensor(codificador.transform(y[filas]), device=dispositivo))

    # sin celda (NaN) queda en 0, la media
    X_val, y_val = tensores(val)
    perdida = nn.CrossEntropyLoss()

    def crear_red(p):
        capas, entrada = [], codigos.shape[1]
        for i in range(p["n_layers"]):
            salida = p[f"hidden_dim_{i}"]
            capas += [nn.Linear(entrada, salida), nn.BatchNorm1d(salida), nn.ReLU(), nn.Dropout(p["dropout"])]
            entrada = salida
        return nn.Sequential(*capas, nn.Linear(entrada, len(codificador.classes_))).to(dispositivo)

    def entrenar(p, filas, epocas, paciencia, trial=None):
        """Devuelve la red en su mejor época de validación, esa accuracy y las curvas."""
        X_tr, y_tr = tensores(filas)
        red = crear_red(p)
        opt = torch.optim.Adam(red.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        mejor, mejores_pesos, sin_mejora, curvas = -1.0, None, 0, []
        for epoca in range(epocas):
            red.train()
            total = 0.0
            # el último lote se descarta: BatchNorm falla con lotes de un solo elemento
            for lote in torch.randperm(len(X_tr), device=dispositivo).split(p["batch_size"])[:-1]:
                opt.zero_grad()
                L = perdida(red(X_tr[lote]), y_tr[lote])
                L.backward()
                opt.step()
                total += L.item() * len(lote)
            red.eval()
            with torch.no_grad():
                salida = red(X_val)
            acc = (salida.argmax(1) == y_val).float().mean().item()
            curvas.append({"train": total / len(X_tr), "val": perdida(salida, y_val).item()})
            if trial is not None:
                trial.report(acc, epoca)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            if acc > mejor:
                mejor, sin_mejora = acc, 0
                mejores_pesos = {k: v.clone() for k, v in red.state_dict().items()}
            else:
                sin_mejora += 1
                if sin_mejora == paciencia:
                    break
        red.load_state_dict(mejores_pesos)
        return red, mejor, pd.DataFrame(curvas)

    busqueda = submuestra(train, y)

    def objetivo(t):
        p = {"n_layers": t.suggest_int("n_layers", 2, 4)}
        for i in range(p["n_layers"]):
            p[f"hidden_dim_{i}"] = t.suggest_int(f"hidden_dim_{i}", 64, 512, step=64)
        p["dropout"] = t.suggest_float("dropout", 0.1, 0.5)
        p["lr"] = t.suggest_float("lr", 1e-4, 1e-2, log=True)
        p["batch_size"] = t.suggest_categorical("batch_size", [128, 256, 512])
        p["weight_decay"] = t.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        return entrenar(p, busqueda, epocas=12, paciencia=3, trial=t)[1]

    params = optimizar(objetivo, n_trials)
    red, _, curvas = entrenar(params, train, epocas=50, paciencia=50)
    with torch.no_grad():
        proba = red(tensores(test)[0]).softmax(1).cpu().numpy()
    return dict(proba=proba, clases=codificador.classes_, info=params, curvas=curvas)


# Los bosques se excluyen en H3-7 y H3-8: con cientos de clases ocupan ~15 GB cada uno.
AUTOGLUON = {
    6: dict(num_bag_folds=8, num_stack_levels=1, excluidos=[]),
    7: dict(num_bag_folds=4, num_stack_levels=1, excluidos=["CAT", "RF", "XT"]),
    8: dict(num_bag_folds=4, num_stack_levels=0, excluidos=["CAT", "RF", "XT"]),
}


def autogluon(X, y, train, val, test, res, nombre, segundos=2 * 3600):
    c = AUTOGLUON[res]
    ruta = cfg.MODELOS_AUTOGLUON / nombre
    shutil.rmtree(ruta, ignore_errors=True)
    datos = X.assign(destino=y)
    predictor = TabularPredictor(label="destino", path=str(ruta), eval_metric="log_loss").fit(
        datos.loc[train.union(val)],
        time_limit=segundos,
        presets="best_quality",
        dynamic_stacking=False,
        num_bag_folds=c["num_bag_folds"],
        num_stack_levels=c["num_stack_levels"],
        excluded_model_types=c["excluidos"],
        num_gpus=1,
        ag_args_fit={"num_gpus": 1},
    )
    proba = predictor.predict_proba(datos.loc[test])
    importancia = predictor.feature_importance(
        datos.loc[test], subsample_size=1000, time_limit=600, silent=True)["importance"]
    ranking = predictor.leaderboard(silent=True)[["model", "score_val", "fit_time"]]
    predictor.delete_models(models_to_keep="best", dry_run=False)
    return dict(
        proba=proba.to_numpy(),
        clases=proba.columns.to_numpy(),
        info=dict(segundos_limite=segundos, mejor_modelo=predictor.model_best, modelos=ranking.to_dict("records")),
        importancia=importancia,
    )
