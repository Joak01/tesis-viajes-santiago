"""EOD + atractores + ingreso por celda -> modelo_destinos[_lightgbm]_ordenado.joblib, el objeto que usa simular.py.

python entrenar_destinos.py [--modelo autogluon|lightgbm]"""
import argparse

import joblib

from atractores import por_celda
from comun import cfg
from refinado import Refinado
from simular import FECHA_EOD, MODELOS, RES, cargar_eod, ingreso_celdas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelo", choices=list(MODELOS), default="autogluon")
    args = parser.parse_args()

    _, viajes, celdas = cargar_eod()
    libres = viajes[viajes["segmento"].notna()].reset_index(drop=True)  # "volver a casa" no se predice
    base = celdas, por_celda(celdas, RES, FECHA_EOD), ingreso_celdas(celdas)
    if args.modelo == "autogluon":
        from refinado_autogluon import RefinadoAutoGluon
        modelo = RefinadoAutoGluon(*base, ruta=cfg.DATOS / "autogluon_destinos_ordenado")
    else:
        modelo = Refinado(*base)
    joblib.dump(modelo.ajustar(libres), MODELOS[args.modelo])
    print(f"{MODELOS[args.modelo]}: {len(libres):,} viajes, {len(celdas)} celdas")


if __name__ == "__main__":
    main()
