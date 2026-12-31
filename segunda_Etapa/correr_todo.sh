#!/usr/bin/env bash
# Base ampliada completa: ~10 h con GPU (~40 min si se usa --modelo lightgbm). Requiere ../generar_datos.py y ../base_censo/correr_todo.sh.
set -euo pipefail
cd "$(dirname "$0")"
python poblacion.py
python atractores.py
python entrenar_destinos.py
python simular.py --dia habil
python simular.py --dia no_habil
python consolidar.py
python validar_censo.py habil
python validar_censo.py no_habil
python validar_modelo.py
python validar_adatrap.py habil
python validar_adatrap.py no_habil
