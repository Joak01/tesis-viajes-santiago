"""Carga, poda y partición única que comparten todos los modelos."""
import h3
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config as cfg


def cargar_viajes():
    df = pd.concat(
        [pd.read_csv(cfg.DATOS / f"data_{t}_pois_ordenado.csv", low_memory=False) for t in cfg.TIPOS_DIA],
        ignore_index=True,
    )
    return podar(df)


def podar(df):
    """Quita celdas con <= MIN_VIAJES como origen o destino, hasta converger."""
    while True:
        antes = len(df)
        for res in cfg.RESOLUCIONES:
            validas = None
            for col in (f"h3_origen_{res}", f"h3_destino_{res}"):
                n = df[col].value_counts()
                celdas = set(n[n > cfg.MIN_VIAJES].index)
                validas = celdas if validas is None else validas & celdas
            df = df[df[f"h3_origen_{res}"].isin(validas) & df[f"h3_destino_{res}"].isin(validas)]
        if len(df) == antes:
            return df.reset_index(drop=True)


def agrupar_fuera_de_santiago(celdas, res):
    dentro = {c for madre in cfg.CELDAS_SANTIAGO for c in h3.cell_to_children(madre, res)}
    sumidero = h3.cell_to_children(cfg.CELDA_FUERA, res)[0]
    return celdas.where(celdas.isin(dentro) | celdas.isna(), sumidero)


def particionar(df, res):
    """Índices train/val/test 70/30 estratificados por destino. Iguales para todos los modelos."""
    y = agrupar_fuera_de_santiago(df[f"h3_destino_{res}"], res)
    train, test = train_test_split(df.index, test_size=cfg.FRAC_TEST, stratify=y, random_state=cfg.SEMILLA)
    train, val = train_test_split(train, test_size=cfg.FRAC_VAL, stratify=y[train], random_state=cfg.SEMILLA)
    return train, val, test


def coordenadas(celdas):
    """Centro de cada celda en km (este, norte). NaN si no hay celda."""
    centros = {c: h3.cell_to_latlng(c) if h3.is_valid_cell(c) else (np.nan, np.nan) for c in celdas.astype(str).unique()}
    lat, lon = np.array([centros[c] for c in celdas.astype(str)]).T
    return pd.DataFrame({"x": lon * 111.32 * np.cos(np.radians(cfg.LATITUD)), "y": lat * 110.9}, index=celdas.index)


def preparar(df, res, sin_leakage=False):
    """Devuelve X (categóricas como dtype category) e y (celda H3 de destino)."""
    categoricas = [c for c in cfg.categoricas(res) if not (sin_leakage and c in cfg.LEAKAGE)]
    X = df[categoricas + cfg.NUMERICAS].copy()
    for col in categoricas:
        if "h3" in col:
            X[col] = agrupar_fuera_de_santiago(X[col], res)
        X[col] = X[col].astype(object).where(X[col].notna(), "sin_dato").astype(str).astype("category")
    for col in [c for c in categoricas if c.startswith("h3_")]:
        X[[f"{col}_x", f"{col}_y"]] = coordenadas(X[col])
    y = agrupar_fuera_de_santiago(df[f"h3_destino_{res}"], res)
    return X, y


def a_codigos(X):
    """Categorías como enteros, para modelos que no aceptan dtype category. De las celdas quedan solo las coordenadas."""
    X = X.drop(columns=[c for c in X if c.startswith("h3_") and X[c].dtype == "category"])
    return X.apply(lambda c: c.cat.codes if c.dtype == "category" else c).astype("float32")
