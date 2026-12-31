#!/usr/bin/env bash
# Base completa: ~15 min. Requiere casen_2017_rm.parquet (casen.py).
set -euo pipefail
cd "$(dirname "$0")"
python ingresos.py
python manzanas.py
python base.py
python validar_ingresos.py
python validar_manzanas.py
