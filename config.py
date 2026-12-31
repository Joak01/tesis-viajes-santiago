import os
from pathlib import Path

RAIZ = Path(os.environ.get("DATOS_TESIS", "/data/jortega"))  # carpeta con todos los datos

# Entradas (solo lectura)
AVES = RAIZ / "viajes_aves/datos_tesis/datos_tesis/aves_git"
AVES_SRC = AVES / "src"
EOD = AVES / "data/external/EOD_STGO"
OSM_PBF = RAIZ / "chile-latest.osm.pbf"

# Salidas
DATOS = RAIZ / "datos_con_feature_engineering_ordenado"
RESULTADOS = Path(__file__).parent / "resultados"
MODELOS_AUTOGLUON = Path(__file__).parent / "modelos_autogluon"

SEMILLA = 42
RESOLUCIONES = [6, 7, 8]

# Datos
ANIO_EOD = 2012
UF_EN_PESOS = 23_000
LATITUD = -33.45  # de Santiago, para pasar grados a km
BBOX_SANTIAGO = [-70.85, -33.75, -70.45, -33.30]
ANILLOS_POI = [1, 2, 3, 4]
TIPOS_DIA = {
    "habil": ["lunes", "martes", "miércoles", "jueves"],
    "viernes": ["viernes"],
    "no_habil": ["sábado", "domingo"],
}

# Celdas H3-4 que cubren Santiago; lo que cae fuera se agrupa en una celda sumidero.
CELDAS_SANTIAGO = [
    "84b2c55ffffffff", "84b2c5dffffffff", "84b2c51ffffffff",
    "84b2c57ffffffff", "84b2c09ffffffff",
]
CELDA_FUERA = "84b2c5bffffffff"

# Partición
MIN_VIAJES = 10
FRAC_TEST = 0.30
FRAC_VAL = 0.15  # del train; selección de hiperparámetros y early stopping

# Variables que casi determinan el destino ("volver a casa" -> hogar)
LEAKAGE = ["Proposito", "ModoAgregado"]

NUMERICAS = [
    "Edad", "NumPer", "NumVeh", "NumBicAdulto", "NumBicNino",
    "IngresoHogar", "HoraIni", "TieneBip", "MontoArr", "IngresoImputado",
]


def categoricas(res):
    return [
        "sexo", "LicenciaConducir", "Relacion", "PaseEscolar", "TramoIngreso",
        "AdultoMayor", "Estudios", "Actividad", "TipoDia", "Proposito",
        "Propiedad", "ModoAgregado", "Periodo", "MontoDiv", "ImputadoDiv",
        "JornadaTrabajo",
        f"h3_origen_{res}", f"h3_hogar_{res}", f"h3_actividad_{res}", f"h3_estudios_{res}",
        *[f"top_pois_h3_{res}_ring_{k}" for k in ANILLOS_POI],
    ]
