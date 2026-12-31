import h3
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, SymLogNorm

SECUENCIAL = LinearSegmentedColormap.from_list("azul", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
DIVERGENTE = LinearSegmentedColormap.from_list("rojo_azul", ["#dc3c3d", "#efefef", "#2370cd"])
VISTA = [-70.86, -70.46, -33.66, -33.28]  # Gran Santiago


def mapa(celdas, paneles, unidad, archivo, divergente=False):
    """Un mapa de celdas H3 por panel, con la misma escala de color."""
    poligonos = [[(lon, lat) for lat, lon in h3.cell_to_boundary(c)] for c in celdas]
    tope = max(np.abs(v).max() for v in paneles.values())
    norma = SymLogNorm(max(tope / 100, 1), vmin=-tope, vmax=tope) if divergente else PowerNorm(0.5, 0, tope)
    fig, ejes = plt.subplots(1, len(paneles), figsize=(6.2 * len(paneles) + 1, 6.6), squeeze=False, layout="constrained")
    for eje, (titulo, valores) in zip(ejes[0], paneles.items()):
        capa = PolyCollection(poligonos, array=np.asarray(valores, float), norm=norma, edgecolor="white", linewidth=0.6,
                              cmap=DIVERGENTE if divergente else SECUENCIAL)
        eje.add_collection(capa)
        eje.set(xlim=VISTA[:2], ylim=VISTA[2:], aspect=1 / np.cos(np.radians(33.45)))
        eje.set_title(titulo, loc="left")
        eje.axis("off")
    fig.colorbar(capa, ax=ejes, shrink=0.7, label=unidad).outline.set_visible(False)
    fig.savefig(archivo, dpi=150)
    plt.close(fig)
