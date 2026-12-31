# Base del Censo 2017 con ingreso y manzana

Rehace la base de la memoria de Camila (*Construcción y análisis de una base de datos masivos y desagregados de una
ciudad*, 2024): a cada persona del Censo se le imputa un ingreso y a cada vivienda, una manzana. De su carpeta se leen
solo los archivos del INE; el código es nuevo. La usa `../segunda_Etapa`.

Salida: `base_censo_ordenado.parquet`, 7,02 millones de personas en 2,24 millones de hogares de la Región Metropolitana.

| Archivo | Contenido |
|---|---|
| `fuentes.py`, `casen.py` | Censo y Casen con las mismas variables |
| `ingresos.py` | Ingreso de hogares y personas |
| `manzanas.py` | Manzana de cada vivienda |
| `base.py` | Unión, con celdas H3 |
| `validar_ingresos.py`, `validar_manzanas.py` | Validación |
| `comparar_metodo_original.py` | Réplica del modelo de ingresos original |

## Método

**Ingreso.** Un LightGBM ordena los hogares por ingreso monetario esperado, según composición, educación, ocupación,
vivienda y perfil de la comuna. Cada hogar del Censo copia el ingreso de uno de los 20 hogares de la Casen con predicción
más parecida. El ingreso del hogar se reparte entre sus miembros según lo que se espera de cada uno.

**Manzana.** El INE publica cuántas viviendas, hogares y personas de cada tipo hay por manzana. Se parte de una
asignación al azar con el número correcto de viviendas y se intercambian pares hasta calzar con esos totales. No usa
Gurobi, e incluye zonas rurales.

## Resultados

**Ingreso, hogares de la Casen no vistos**

| Modelo | R² (pesos) | R² (log) | Correlación de orden |
|---|---|---|---|
| Este | 0,42 | 0,65 | 0,82 |
| Original, réplica | 0,08 | 0,49 | 0,77 |
| Original, réplica, sin escalar el Censo | -0,07 | 0,27 | 0,61 |
| Original, réplica, evaluada en sus datos de entrenamiento | 0,88 | 0,89 | 0,95 |

**Ingreso imputado en el Censo**

- Mediana del hogar: 763 mil pesos, contra 767 mil en la Casen. Gini: 0,49 contra 0,50.
- Contra la EOD 2012, que no se usó: correlación 0,92 entre celdas H3-7 y 0,84 dentro de cada comuna.

**Manzanas**

- La diferencia con los totales del INE es 0,5 %; al azar, 20,8 %.
- Si se oculta un atributo a la asignación, igual recupera sus diferencias entre manzanas de una zona: correlación 0,86
  en inmigrantes, 0,82 en mayores de 65, 0,45 en pueblos originarios. Al azar es cercana a 0.

## Problemas del código original

- `MII_3Imp_RF.py`, líneas 81, 92 y 325: el modelo se entrena con variables escaladas y se aplica al Censo sin escalar.
- `MII_3Imp_RF.py`, líneas 145 a 159: el R² se calcula sobre los datos de entrenamiento.
- `MII_1Variablescomunes.py`, función `tipotrab`: las ramas del Censo (CIIU 4) quedan corridas respecto de la Casen
  (CIIU 3). El 83 % de los ocupados con rama declarada cae en un grupo distinto; el comercio, por ejemplo, en el de la
  construcción.

La réplica usa sus variables y Random Forest, pero no separa las comunas en cuatro grupos. Sus archivos de salida no
están disponibles, así que no se comparó con ellos.

## Limitaciones

- El ingreso es verosímil en conjunto, no el real de cada hogar. Sirve por barrio o grupo.
- La Casen no llega a hogares de ingreso muy alto, y la base hereda ese límite.
- Quien trabaja puertas adentro queda sin ingreso, y 13 mil personas, sin manzana: el INE no publica su ubicación.
- El conteo de inmigrantes del INE no se pudo reproducir exactamente (3 % de diferencia).
