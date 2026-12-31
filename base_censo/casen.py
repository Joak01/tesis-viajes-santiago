"""Casen 2017 (Ministerio de Desarrollo Social) -> casen_2017_rm.parquet, solo Región Metropolitana.

Antes: bsdtar -xf casen_2017_stata.rar   (7z no soporta el archivo; bsdtar avisa un error de CRC, pero el contenido
de la región es idéntico al de la versión SPSS oficial)"""
import pandas as pd

from fuentes import CASEN

COLUMNAS = ["region", "folio", "comuna", "zona", "expr", "varunit", "sexo", "edad", "pco1", "activ", "e6a", "esc", "rama1",
            "v1", "v2", "v4", "v6", "v20", "v27a", "ytotcor", "ymonecorh"]


def main():
    partes = pd.read_stata(CASEN.parent / "Casen 2017.dta", columns=COLUMNAS, convert_categoricals=False, chunksize=60_000)
    casen = pd.concat([p[p["region"] == 13] for p in partes])
    casen.to_parquet(CASEN)
    print(f"{CASEN}: {len(casen):,} personas, {casen['folio'].nunique():,} hogares")


if __name__ == "__main__":
    main()
