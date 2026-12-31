# Predicción de destinos de viaje (EOD 2012, Santiago)

Código de los experimentos de la tesis, desde la EOD hasta las tablas y figuras.

```bash
./correr_todo.sh
```

Retoma lo que falte si se interrumpe. También se puede correr por partes:

```bash
python generar_datos.py                              # 3 min
python entrenar.py rf --res 7                        # rf, lgbm, mlp, autogluon o candidatas; res 6, 7 u 8
python entrenar.py autogluon --res 7 --sin-leakage   # sin Proposito ni ModoAgregado
python evaluar.py                                    # baselines, metricas.csv y figuras
```

| Archivo | Contenido |
|---|---|
| `config.py` | Rutas, variables, partición y constantes |
| `generar_datos.py` | EOD + OpenStreetMap → `data_{habil,viernes,no_habil}_pois_ordenado.csv` |
| `datos.py` | Carga, poda de celdas y split único 70/30 |
| `baselines.py` | Naive y entrópico |
| `modelos.py` | Random Forest, LightGBM, MLP y AutoGluon |
| `candidatas.py` | Modelo de elección: puntúa cada par (viaje, celda candidata) |
| `entrenar.py` | Entrena un modelo y guarda sus predicciones en `resultados/` |
| `evaluar.py` | Tabla de métricas y figuras |
| `base_censo/` | Censo 2017 con ingreso y manzana por persona |
| `segunda_Etapa/` | Base de viajes ampliada al Censo |

## Datos

No están en el repositorio. Se bajan de Google Drive (`datos_tesis.zip`) y se descomprimen conservando las carpetas:

```bash
pip install -r requirements.txt
export DATOS_TESIS=/ruta/a/los/datos   # por defecto, /data/jortega
unzip datos_tesis.zip -d "$DATOS_TESIS"
```

El zip no trae los modelos AutoGluon. Para simular sin ellos se usa `simular.py --modelo lightgbm`; para tener el de
destinos, `entrenar_destinos.py`.

Los resultados quedan en `$DATOS_TESIS/datos_con_feature_engineering_ordenado/`. El Censo, la Casen, la EOD y ADATRAP
tienen sus propias condiciones de uso.

## Diferencias con EXPS_FINALES

**Errores corregidos**

- Naive: devolvía la celda de actividad para todos los viajes, sin aplicar la regla horaria.
- Entrópico: Furness aplicaba O y D dos veces, así que los totales por zona no se cumplían. Beta se elegía con el test.
- `ImputadoDiv`, `ImputadoArr` e `IngresoImputado` son indicadores 0/1/2 y se dividían por la UF: quedaban siempre en 0.
- RF y MLP elegían hiperparámetros (y MLP también la época) con el test. Ahora usan validación.
- Los modelos usaban splits distintos (70/30 y 80/20). Ahora comparten uno, y el test canónico ya no hace falta.

**Cambios de modelado**

- Las celdas H3 entran como coordenadas en km. LightGBM y AutoGluon reciben además la celda como categoría.
- Modelo de candidatas, nuevo: puntúa cada celda según si es el hogar, trabajo, estudio u origen, su distancia a ellos
  y los viajes históricos.

**Decisiones**

- Los montos en UF conservan decimales; antes algunos se truncaban a enteros.
- "Sin lugar de trabajo o estudio" es una categoría propia, separada de "fuera de Santiago".
- El entrópico usa conteos de viajes, no factores de expansión, igual que la matriz de test.
- AutoGluon excluye los bosques en H3-7 y H3-8, porque ocupan unos 15 GB cada uno.

**No se trasladó**: POIs ficticios, categorías de POIs (solo se usa el total por celda), `top_pois_absolute`
(constante), resoluciones 9 y 10, anillos 5 a 10, SHAP y las curvas de `comparacion_curvas.ipynb`, que tienen
valores escritos a mano.
