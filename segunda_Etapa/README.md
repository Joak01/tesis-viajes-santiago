# Segunda etapa: base de viajes ampliada al Censo 2017

Asigna a cada persona del Censo un día hábil y uno inhábil de viajes, con origen y destino en H3-7, según la dinámica
de la EOD 2012. Vale como distribución de viajes, no como predicción individual.

## Salida

En `/data/jortega/datos_con_feature_engineering_ordenado/`:

| Tabla | Contenido |
|---|---|
| `base_ampliada_personas_ordenado.parquet` | 6,84 millones de personas: hogar, manzana, comuna, celdas H3, edad, estudios, actividad, ingreso, viajes por tipo de día |
| `base_ampliada_viajes_ordenado.parquet` | 22,5 millones de viajes: propósito, hora, periodo, origen, destino, km |

La versión anterior, con LightGBM, quedó con `_lightgbm_` en el nombre. Se cruzan por `persona`. `tipo_dia` distingue `habil` (lunes a jueves, como en la primera etapa) de `no_habil` (sábado
y domingo). `periodo` es mañana (5 a 12), tarde (12 a 20) o noche.

## Uso

```bash
./correr_todo.sh                                          # todo, desde la base del Censo (~10 h)
python simular.py --dia no_habil                          # un tipo de día (habil, no_habil o viernes)
python simular.py --modelo lightgbm                       # casi igual a AutoGluon, en minutos en vez de horas
python simular.py --modelo logit --escenario escenarios/mi_polo.csv
python validar_adatrap.py no_habil                        # contra viajes con tarjeta Bip!
```

| Archivo | Contenido |
|---|---|
| `comun.py`, `poblacion.py` | EOD y Censo (`../base_censo`) con las mismas variables |
| `atractores.py` | Puntos de interés de OpenStreetMap, Metro y población, con fecha de apertura |
| `modelo.py`, `refinado.py`, `refinado_autogluon.py` | Elección de destino: logit, y su corrección con LightGBM o AutoGluon |
| `entrenar_destinos.py` | Entrena y guarda el modelo |
| `simular.py` | Genera los viajes |
| `consolidar.py` | Arma las dos tablas |
| `validar_modelo.py`, `validar_censo.py` | Validación con la EOD |
| `validar_adatrap.py` | Validación externa con ADATRAP |
| `comparar_autogluon.py`, `comparar_escenario.py` | Otras comparaciones |

## Método

1. **Día.** Cada persona copia los propósitos y horas (o no viajar) de alguien de la EOD encuestado en ese tipo de día,
   con igual actividad, tramo de edad, sexo, estudios y quintil de ingreso.
2. **Destino.** "Volver a casa" va al hogar. El resto lo elige un modelo en dos partes: un logit por propósito, con los
   atractores de cada celda y las distancias al origen y al hogar, y un AutoGluon que lo corrige según persona, hora,
   tipo de día e ingreso medio de la celda.
3. **Cadena.** El origen de cada viaje es el destino del anterior. El segundo viaje al trabajo o al estudio repite celda.

No se usa lo que el Censo no tiene: dirección de trabajo o estudio, vehículos, modo.

## Resultados

**Elección del modelo.** Destino en 5.320 hogares de la EOD no vistos, sin regresos al hogar, con las variables que el
Censo tiene:

| Modelo | Top-1 | Top-5 | Top-10 | Log-loss |
|---|---|---|---|---|
| AutoGluon solo | 22,3 % | 52,0 % | 65,2 % | 3,456 |
| Logit | 21,7 % | 51,2 % | 65,2 % | 3,451 |
| Logit + LightGBM | 23,0 % | 53,4 % | 66,5 % | 3,329 |
| **Logit + AutoGluon** | 23,1 % | 53,6 % | 67,1 % | 3,312 |

La base se generó sin los LightGBM internos de AutoGluon, que multiplican por seis el tiempo y aportan poco.
El AutoGluon de la primera etapa no se puede aplicar al Censo: usa la dirección de trabajo y el modo. Los de la tabla se
entrenaron de nuevo sin ellas.

**Matriz OD contra los viajes reales de esos hogares**, con LightGBM (AutoGluon da casi lo mismo). CPC es la parte común de dos matrices; 1 es idéntica.

| | CPC | CPC sin regresos | Distancia media |
|---|---|---|---|
| Hábil, simulación | 0,553 | 0,511 | 6,8 km (real 6,7) |
| Hábil, otros hogares reales | 0,552 | 0,504 | 6,7 km |
| Inhábil, simulación | 0,360 | 0,321 | 6,2 km (real 6,7) |
| Inhábil, otros hogares reales | 0,343 | 0,295 | 6,7 km |

La simulación se parece a los viajes reales tanto como una muestra de otros hogares reales del mismo tamaño.

**Censo contra EOD expandida**

| | Hábil: EOD | Hábil: Censo | Inhábil: EOD | Inhábil: Censo |
|---|---|---|---|---|
| Viajes por persona | 1,92 | 1,91 | 1,35 | 1,38 |
| Distancia media | 6,3 km | 6,7 km | 6,6 km | 6,2 km |
| Viajes en la misma celda | 17,8 % | 17,9 % | 17,2 % | 20,3 % |
| Correlación de llegadas por celda | | 0,991 | | 0,958 |
| CPC H3-7 (azar muestral) | | 0,619 (0,600) | | 0,439 (0,440) |
| CPC H3-6 (azar muestral) | | 0,847 (0,880) | | 0,750 (0,805) |

**Validación externa: ADATRAP**

ADATRAP reconstruye los viajes en bus y Metro desde la tarjeta Bip!. No se usó para ajustar nada. La base no trae modo,
así que cada viaje se pesa por su probabilidad de hacerse en transporte público, estimada con la EOD (AUC 0,86). El hábil
se compara con cinco días de abril de 2017; el inhábil, con el 19 y 20 de mayo de 2018.

| Día completo | Hábil: CPC H3-7 | H3-6 | Corr. llegadas | Inhábil: CPC H3-7 | H3-6 | Corr. llegadas |
|---|---|---|---|---|---|---|
| **Base, AutoGluon** | 0,673 | 0,812 | 0,972 | 0,669 | 0,816 | 0,959 |
| Base, LightGBM | 0,672 | 0,812 | 0,972 | 0,666 | 0,815 | 0,959 |
| Base, logit | 0,660 | 0,800 | 0,967 | | | |
| Base sin relación entre origen y destino | 0,595 | 0,702 | 0,972 | 0,557 | 0,652 | 0,959 |
| EOD 2012, viajes en bus y Metro | 0,497 | 0,792 | 0,957 | 0,309 | 0,663 | 0,889 |
| ADATRAP de otro año (2012 y 2019) | 0,913 | 0,957 | 0,999 | 0,933 | 0,965 | 0,998 |

- La base se acerca más a los viajes registrados que la propia EOD, sobre todo por celda H3-7 y en fin de semana.
- Entre 2012 y 2017 los viajes de ADATRAP casi no cambiaron de patrón: usar la dinámica de 2012 es razonable.
- En la punta mañana las salidas por celda calzan menos (correlación 0,72; 0,55 en la EOD).
- La base da 13 % más viajes en transporte público que ADATRAP en día hábil y 59 % más en inhábil. ADATRAP no ve la evasión.

## Agregar un polo

Un CSV en `escenarios/` con columnas `lat, lon, categoria, cantidad, desde`. Una cantidad negativa quita atracción. Las
categorías están en `atractores.py`; las que terminan en `_m2` van en miles de m².

- Un mall se describe por lo que contiene (`comercio`, `gastronomia`, `oficina_m2`): `mall_m2` casi no pesa.
- Redistribuye viajes: no crea viajes nuevos ni cambia dónde vive la gente.
- **Usar `--modelo logit`** en la base y en el escenario. Al esconder un tercio de las celdas, para las 50 con más
  llegadas el logit predice el 91 % de los viajes reales y el modelo completo el 71 %.
- Ejemplo: la torre de oficinas de Costanera Center (84 mil m²), sobre los atractores de 2012, suma unos 6.800 viajes
  hábiles a su celda (+2,4 %), el 91 % de trabajo.

Se entrena con lo que existía en 2012 y se simula con lo de abril de 2017, sin las Líneas 3 y 6 del Metro.

## Limitaciones

- Los puntos de interés son del OpenStreetMap actual y solo 219 traen fecha. El resto se supone anterior a la EOD.
- La validación externa cubre solo transporte público. Auto, caminata y bicicleta no se contrastaron con datos de 2017.
- El día inhábil se apoya en 11.915 personas encuestadas, contra 31.051 del hábil. A nivel de pares de celdas es más
  incierto.
- En 1,3 % de los viajes la hora es menor que la del anterior. Viene de la EOD (1,1 %): casi todos son regresos de
  madrugada.
- Los dos días de una persona se generan por separado: su lugar de trabajo puede no coincidir entre ellos.
