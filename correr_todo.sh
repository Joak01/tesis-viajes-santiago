#!/usr/bin/env bash
# Regenera datos, modelos, tablas y figuras. Se puede interrumpir: retoma lo que falte.
set -euo pipefail
cd "$(dirname "$0")"

[ -f "${DATOS_TESIS:-/data/jortega}/datos_con_feature_engineering_ordenado/data_no_habil_pois_ordenado.csv" ] || python generar_datos.py

entrenar() { [ -f "resultados/$3_h3_$2.json" ] || python entrenar.py "$1" --res "$2" ${4:-}; }

for res in 6 7 8; do
    for modelo in rf lgbm mlp autogluon candidatas; do
        entrenar "$modelo" "$res" "$modelo"
    done
    for modelo in autogluon candidatas; do
        entrenar "$modelo" "$res" "${modelo}_sin_leakage" --sin-leakage
    done
done
python evaluar.py
