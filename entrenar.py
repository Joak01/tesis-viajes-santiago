"""python entrenar.py {rf,lgbm,mlp,autogluon,candidatas} --res {6,7,8} [--sin-leakage]"""
import argparse
import json
import time

import numpy as np

import config as cfg
import modelos
from candidatas import candidatas
from datos import cargar_viajes, particionar, preparar


def resumir(proba, clases, y_test):
    """Lo que necesita evaluar.py: predicción, confianza, y posición y probabilidad del destino real."""
    real = y_test.map({c: i for i, c in enumerate(clases)}).to_numpy()[:, None]
    p_real = np.take_along_axis(proba, real, axis=1)
    # Los empates se ordenan por columna, igual que argmax.
    antes = (proba > p_real) | ((proba == p_real) & (np.arange(len(clases)) < real))
    return dict(
        pred=np.asarray(clases, dtype=str)[proba.argmax(1)],
        confianza=proba.max(1),
        rango=1 + antes.sum(1),
        p_real=p_real.ravel(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modelo", choices=["rf", "lgbm", "mlp", "autogluon", "candidatas"])
    parser.add_argument("--res", type=int, choices=cfg.RESOLUCIONES, required=True)
    parser.add_argument("--sin-leakage", action="store_true", help="excluye Proposito y ModoAgregado")
    args = parser.parse_args()
    nombre = f"{args.modelo}{'_sin_leakage' if args.sin_leakage else ''}_h3_{args.res}"

    viajes = cargar_viajes()
    train, val, test = particionar(viajes, args.res)
    X, y = preparar(viajes, args.res, args.sin_leakage)

    inicio = time.time()
    if args.modelo == "autogluon":
        r = modelos.autogluon(X, y, train, val, test, args.res, nombre)
    else:
        f = {"rf": modelos.random_forest, "lgbm": modelos.lightgbm, "mlp": modelos.mlp, "candidatas": candidatas}[args.modelo]
        r = f(X, y, train, val, test)
    r["info"]["segundos"] = round(time.time() - inicio)

    cfg.RESULTADOS.mkdir(exist_ok=True)
    resumen = resumir(r["proba"], r["clases"], y[test])
    np.savez_compressed(cfg.RESULTADOS / f"{nombre}.npz", **resumen)
    for extra in ("importancia", "curvas"):
        if extra in r:
            r[extra].to_csv(cfg.RESULTADOS / f"{nombre}_{extra}.csv")
    (cfg.RESULTADOS / f"{nombre}.json").write_text(json.dumps(r["info"], indent=2, default=float))
    print(f"{nombre}: accuracy {(resumen['rango'] == 1).mean():.3f} ({r['info']['segundos']} s)")


if __name__ == "__main__":
    main()
