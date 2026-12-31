"""Baselines de la tesis: reglas naive y modelo entrópico doblemente acotado (Wilson)."""
import numpy as np
import pandas as pd

BETAS = [0, 0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2]


def predecir_naive(df, res, train, test):
    """Antes de las 9 viaja a su actividad (trabajo, estudio o destino más común); después, al hogar."""
    v = df.loc[test]
    actividad = (
        v[f"h3_actividad_{res}"]
        .fillna(v[f"h3_estudios_{res}"])
        .fillna(df.loc[train, f"h3_destino_{res}"].mode()[0])
    )
    return actividad.where(v["HoraIni"] < 9, v[f"h3_hogar_{res}"])


def furness(O, D, F, max_iter=1000, tol=1e-6):
    """T_ij = A_i O_i B_j D_j F_ij, con sum_j T_ij = O_i y sum_i T_ij = D_j."""
    A = np.ones(len(O))
    for _ in range(max_iter):
        B = 1 / (F.T @ (A * O))
        A_nuevo = 1 / (F @ (B * D))
        convergio = np.allclose(A, A_nuevo, rtol=tol, atol=0)
        A = A_nuevo
        if convergio:
            break
    return (A * O)[:, None] * F * (B * D)[None, :]


def matriz_od(origen, destino, zonas):
    return pd.crosstab(origen, destino).reindex(index=zonas, columns=zonas, fill_value=0)


def ajustar_entropico(origen, destino, minutos, zonas, beta):
    observada = matriz_od(origen, destino, zonas)
    costo = minutos.groupby([origen, destino]).mean().unstack().reindex(index=zonas, columns=zonas)
    costo = costo.fillna(costo.max().max())  # par sin viajes observados: el costo más alto
    # Una zona sin viajes de train en un sentido aporta masa despreciable, no cero.
    O = observada.sum(axis=1).clip(lower=1e-6).to_numpy(float)
    D = observada.sum(axis=0).clip(lower=1e-6).to_numpy(float)
    T = furness(O, D * O.sum() / D.sum(), np.exp(-beta * costo.to_numpy()))
    return pd.DataFrame(T, index=zonas, columns=zonas)


def predecir_entropico(df, res, train, val, test):
    """Matriz OD esperada para el test. Beta se elige en validación."""
    origen, destino = df[f"h3_origen_{res}"], df[f"h3_destino_{res}"]
    zonas = sorted(set(origen) | set(destino))

    def ajustar(filas, beta):
        return ajustar_entropico(origen[filas], destino[filas], df.loc[filas, "TiempoViaje"], zonas, beta)

    obs_val = matriz_od(origen[val], destino[val], zonas)

    def rmse(beta):
        T = ajustar(train, beta) * len(val) / len(train)
        return np.sqrt(((T - obs_val) ** 2).to_numpy().mean())

    beta = min(BETAS, key=rmse)
    todo_train = train.union(val)
    return ajustar(todo_train, beta) * len(test) / len(todo_train), beta
