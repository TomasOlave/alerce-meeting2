# Clustering y anomalías en curvas de luz de estrellas periódicas

Proyecto del curso EL4106 Inteligencia Computacional, grupo 5B (Gabriel Fonseca y Tomás Olave).

Se usan las features de ALeRCE-ZTF de 8419 estrellas periódicas de cinco clases (CEP, DSCT, EB, LPV y RRL).
Tres detectores de anomalías trabajan sobre el espacio latente (10 dimensiones) de un autoencoder:

- **GMM** (mezcla de gaussianas, implementación propia con EM, sin etiquetas): una estrella es rara si cae en
  una zona de baja densidad.
- **DAGMM** (autoencoder y GMM entrenados juntos, sin etiquetas): una estrella es rara si su energía es alta.
- **MCDSVDD** (Multi-Class Deep SVDD, con etiquetas): una estrella es rara si queda lejos del centro de todas
  las clases.

Se comparan con el protocolo de Pérez-Carrasco et al. (2023), que esconde una clase y mide si cada detector
la encuentra (AUROC). MCDSVDD, el mejor, se usa después para buscar anomalías en las 8419 estrellas.

## Qué se entrega

| Ruta | Contenido |
|---|---|
| `notebooks/detector_anomalias.ipynb` | **Notebook principal**, con sus resultados guardados: datos, preprocesamiento, modelos, protocolo del paper, detección de anomalías y estrategias probadas |
| `src/ic_project/` | Implementación (ver abajo) |
| `scripts/run_detector_anomalias.py` | Corre la primera parte del notebook (modelos y métricas en test) desde la terminal |
| `scripts/run_protocolo_mcdsvdd.py` | Protocolo del paper: cada clase como anomalía, AUROC y AUPRC en 5 folds |
| `scripts/buscar_candidatos.py` | Puntúa las 8419 estrellas con validación cruzada (MCDSVDD, GMM y DAGMM) |
| `scripts/experimentos/` | Experimentos de las estrategias probadas: validación del GMM propio, DAGMM, variantes de preprocesamiento, preprocesamiento de AnomalyALeRCE y features de Sánchez-Sáez et al. (2021) |
| `scripts/experimentos/sin_pytorch/` | Reimplementación en NumPy del autoencoder y MCDSVDD (gradientes verificados) usada para la comparación con el preprocesamiento de AnomalyALeRCE |
| `resultados/principal/` | Resultados del detector final: protocolo por fold, puntajes de validación cruzada y listas de candidatos |
| `resultados/estrategias_probadas/` | Resultados de las estrategias que se probaron y no se adoptaron |
| `tests/` | Pruebas automáticas |
| `presentacion_final/` | Presentación final (LaTeX y PDF) y el script que genera sus figuras |
| `presentacion/` | Presentación preliminar (meeting 2) |
| `data/raw/` | Lugar donde van los datos (no están en el repositorio) |

Archivos de `src/ic_project/`:

| Archivo | Contenido |
|---|---|
| `datos.py` | Carga de los parquet y datos sintéticos para las pruebas |
| `preprocesamiento.py` | Partición 70/15/15 y preprocesamiento (ajustado solo con train) |
| `preprocesamiento_alerce.py` | Preprocesamiento de AnomalyALeRCE (opcional, no se usa en el detector final) |
| `modelos.py` | Autoencoder y MCDSVDD |
| `gmm.py` | Mezcla de gaussianas con EM, implementación propia |
| `dagmm.py` | DAGMM (Zong et al. 2018) |
| `protocolo.py` | Protocolo de evaluación del paper |
| `anomalias.py` | Umbral por centro, categorías de las anomalías y features que más se desvían |
| `candidatos.py` | Validación cruzada sobre todas las estrellas, período de Lomb-Scargle y listas de candidatos |
| `clustering.py`, `importancia.py`, `visualizacion.py` | Métricas de clustering, importancia de features con random forest y figuras |
| `config.py` | Hiperparámetros y listas de features |

## Cómo revisarlo

El notebook se entrega con sus resultados guardados, así que se puede leer sin ejecutarlo:

1. **Datos** (sección 1): datos faltantes, escalas, preprocesamiento y partición, importancia de features y
   curvas de luz.
2. **Modelos** (sección 2): GMM con 140 features (descripción de los grupos), GMM y DAGMM con 30 features,
   MCDSVDD con 140 y su comparación en test.
3. **Detección de anomalías** (sección 3): protocolo del paper, puntaje de todas las estrellas con validación
   cruzada, anomalías que vienen de datos dudosos, candidatos de MCDSVDD y del GMM, y revisión visual.
4. **Estrategias probadas** (sección 4): variantes de preprocesamiento, filtrar estrellas, preprocesamiento
   de AnomalyALeRCE y features de Sánchez-Sáez et al.

## Resultados principales

### Protocolo del paper

`protocolo.py` implementa la evaluación de Pérez-Carrasco et al. (2023, sección 4): 80/20 estratificado, 5
folds dentro del 80%, cada clase se saca del entrenamiento y se busca en un test con 10% de anomalías. AUROC
en test, media ± desviación sobre los 5 folds (`resultados/principal/protocolo_por_fold.csv`):

| Clase como anomalía | MCDSVDD (140) | Autoencoder (140) | GMM (30) | DAGMM (30) |
|---|---|---|---|---|
| CEP | 0.86 ± 0.02 | 0.62 ± 0.01 | 0.71 ± 0.02 | 0.71 ± 0.01 |
| DSCT | 0.74 ± 0.04 | 0.57 ± 0.00 | 0.53 ± 0.03 | 0.41 ± 0.01 |
| EB | 0.81 ± 0.02 | 0.73 ± 0.01 | 0.61 ± 0.02 | 0.57 ± 0.01 |
| LPV | 0.80 ± 0.01 | 0.97 ± 0.00 | 0.99 ± 0.00 | 0.99 ± 0.01 |
| RRL | 0.83 ± 0.01 | 0.44 ± 0.01 | 0.52 ± 0.01 | 0.40 ± 0.01 |
| **Promedio** | **0.81** | 0.67 | 0.67 | 0.62 |

MCDSVDD es el mejor en 4 de 5 clases. Los detectores sin etiquetas encuentran casi perfecto las LPV, que
quedan aisladas en el latente, pero no las clases de período corto, que se mezclan. DAGMM pone el 84% de
las estrellas en un solo componente, y por eso queda bajo 0.5 en DSCT y RRL.

### Clustering en test (semilla 42)

| Modelo | Features | ARI | NMI |
|---|---|---|---|
| GMM | 30 | 0.247 | 0.337 |
| DAGMM | 30 | 0.159 | 0.265 |
| MCDSVDD (centro más cercano, usa etiquetas) | 140 | 0.775 | 0.724 |

### Anomalías en las 8419 estrellas

Cada estrella se puntúa con un modelo que no la vio (validación cruzada en 5 partes). Es anomalía si su
distancia al centro supera el umbral de ese centro (percentil 99 de validación). Categorías: **posible error
de datos** (menos de 6 detecciones en g o en r, o período en alias de 1 día), **otra clase** (su centro más
cercano es de otra clase) y **candidato** (el resto).

- MCDSVDD marca **138 anomalías** (1.6%): 83 posibles errores de datos (60%), 23 de otra clase y 32
  candidatos. Pocas detecciones y período en alias son unas 3 veces más frecuentes entre las anomalías que
  en el total.
- Con 5 semillas, 28 de las 138 superan el umbral en 4 o 5 de ellas: son las más estables.
- GMM y MCDSVDD casi no coinciden (Jaccard 0.02): el GMM marca sobre todo LPV extremas. Por eso MCDSVDD es el
  detector principal y el GMM queda como lista aparte (`resultados/principal/candidatos_gmm.csv`).

## Implementación y decisiones

### GMM propio

`src/ic_project/gmm.py` implementa la mezcla de gaussianas de covarianza completa solo con NumPy:
inicialización con k-means++, pasos E y M de EM, criterio de convergencia, log-verosimilitud de cada objeto
y BIC. Conserva la interfaz de `sklearn.mixture.GaussianMixture` (`fit`, `predict`, `predict_proba`,
`score_samples`, `bic`, `means_`, `precisions_`).

Se validó contra scikit-learn (`tests/test_gmm.py` y `scripts/experimentos/comparar_gmm.py`). Partiendo de
los mismos parámetros iniciales, los dos llegan a los mismos parámetros con diferencias de 1e-15 y en las
mismas iteraciones. Con inicializaciones distintas pueden terminar en óptimos locales distintos, con casi la
misma log-verosimilitud pero distinto ARI: EM maximiza la verosimilitud, no el acuerdo con las clases.

### MCDSVDD

`modelos.entrenar_mcdsvdd` sigue a Pérez-Carrasco et al. (2023, sección 3) y a su código
([AnomalyALeRCE](https://github.com/mperezcarrasco/AnomalyALeRCE)): el encoder parte del autoencoder
preentrenado, los centros son la media del latente de cada clase y se minimiza la ecuación 5 (distancia media
dentro de cada clase, sumada sobre las clases, así que cada clase pesa lo mismo) con weight decay
λ = 0.5·10⁻⁶. Adam con lr 1e-4, batch 1024 y early stopping con paciencia 100 sobre la pérdida de validación.
La última capa del encoder no tiene sesgo, para evitar el colapso a un punto.

### DAGMM

`dagmm.py` sigue a Zong et al. (2018): una red de compresión (el mismo autoencoder) entrega el latente y dos
medidas del error de reconstrucción; una red de estimación da la pertenencia a cada componente; con ella se
calculan los parámetros de la mezcla y la energía. Se entrena de punta a punta con reconstrucción
+ 0.1 · energía + 0.005 · penalización de covarianzas (pesos del paper), desde cero.

### Preprocesamiento

`PREPROCESAMIENTO = "actual"` en `config.py`, ajustado solo con train y sin filtrar estrellas:

1. Se descartan 38 de las 178 features: 20 cuyo faltante no es físico (no-detecciones previas a la primera
   alerta y colores AllWISE) y 18 poco importantes o con muchos faltantes según un random forest
   (`FEATURES_EXCLUIDAS`, sobre todo versiones de la banda r). Quedan 140; el random forest clasifica igual de
   bien que con las 178.
2. Logaritmo del período y de las features de cola larga (arcsinh para `MHPS_ratio`).
3. Recorte en los percentiles 1 y 99.
4. Imputación con la mediana y z-score.

### Features de cada modelo

GMM y DAGMM usan las 30 features más importantes de la columna *Periodic* de la Tabla 5 de Sánchez-Sáez et al.
(2021) (`FEATURES_GMM_DAGMM`); MCDSVDD y el autoencoder usan las 140. Con las 30, el AUROC del GMM sube de
0.59 a 0.67 (mejor en 24 de 25 folds), mientras que MCDSVDD baja de 0.81 a 0.77. Detalle en
`resultados/estrategias_probadas/features_sanchez_saez/RESULTADOS.md`.

### Hiperparámetros

Están en `src/ic_project/config.py` y se eligieron con el conjunto de **validación**, nunca con test:

| Constante | Valor | Cómo se eligió |
|---|---|---|
| `Z_DIM` | 10 | Se probaron 4, 6, 8, 10, 12 y 16 con 3 semillas. Con 10, el ARI del GMM en validación fue 0.264 ± 0.028, contra 0.216 ± 0.018 con 8, y MCDSVDD también quedó mejor. |
| `N_COMPONENTES_GMM` | 5 | Se probaron 5, 8, 10, 12 y 15. El ARI baja al agregar componentes (0.27 con 5, 0.24 con 10). |
| `EPOCAS_AE` | 100 | Es un tope. El early stopping con validación paró entre las épocas 28 y 64. |
| `PERCENTIL_ANOMALIA` | 99 | Umbral de anomalía de cada centro, calibrado con validación. |

La semilla (42) no se ajusta: elegir la semilla que da mejor resultado es ajustar al azar.

## Estrategias probadas y no adoptadas

| Estrategia | Resultado | Detalle |
|---|---|---|
| Variantes de preprocesamiento: quitar features de observación, imputación KNN o iterativa, quitar redundancia, PCA, otros recortes y escalas | Ninguna mejora a la elegida | `resultados/estrategias_probadas/preprocesamiento/` |
| Filtrar estrellas con pocas detecciones | Sube el AUROC solo porque evalúa sobre estrellas más fáciles; se prefirió no filtrar y marcar esas anomalías como error de datos | `resultados/estrategias_probadas/filtro_estrellas/` |
| Preprocesamiento de AnomalyALeRCE (filtro de ≥ 6 detecciones, 154 features, rangos fijos + log + tanh, NaN = −1.1), con 4 errores de su tabla corregidos | A igualdad de estrellas no mejora: MCDSVDD 0.827 → 0.807, GMM (ARI en test) 0.314 → 0.107. Sus rangos están pensados para todas las clases de ALeRCE | `resultados/estrategias_probadas/preprocesamiento_alerce/RESULTADOS.md` |
| GMM con 140 features | Agrupa mejor (ARI 0.33) pero detecta casi al azar (AUROC 0.59) | `resultados/estrategias_probadas/features_sanchez_saez/` |
| MCDSVDD con las 30 features | Baja de 0.81 a 0.77 | ídem |
| VaDE (autoencoder variacional con mezcla de gaussianas) y GMM por clase | No superaron a MCDSVDD (VaDE: AUROC 0.66) | Presentación final, anexo |
| Un solo ranking combinando los tres detectores | Casi no coinciden; se dejó MCDSVDD como detector principal y el GMM como lista aparte | Presentación final, anexo |

## Instalación

Requiere Python 3.11 o superior y [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --dev
```

Esto crea el entorno `.venv` con las versiones exactas de `uv.lock`. Para el notebook, usar ese entorno como
kernel.

## Datos

Los datos no están en el repositorio porque pesan cerca de 590 MB (el `.gitignore` excluye los `.parquet`).
Hay que copiar estos tres archivos en `data/raw/`:

| Archivo | Contenido |
|---|---|
| `oids.parquet` | Clase ALeRCE de 9829 objetos |
| `features.parquet` | 178 features de 8419 objetos |
| `lcs.parquet` | Detecciones de las curvas de luz (5189550 filas) |

El notebook busca los datos en `data/raw/` tanto si se abre desde `notebooks/` como desde la raíz del
repositorio.

## Cómo ejecutar

- **Notebook.** `notebooks/detector_anomalias.ipynb`. Lee los resultados largos ya guardados en
  `resultados/principal/`; si no están, los calcula.
- **Protocolo del paper** (dos corridas, cerca de dos horas en CPU):

  ```bash
  uv run python scripts/run_protocolo_mcdsvdd.py
  ```

- **Puntajes de todas las estrellas** (cerca de 40 minutos en CPU):

  ```bash
  uv run python scripts/buscar_candidatos.py
  ```

- **Modelos y métricas en test, sin abrir Jupyter:**

  ```bash
  uv run python scripts/run_detector_anomalias.py
  ```

- **Pruebas.**

  ```bash
  uv run pytest -q
  ```

  Verifican que no haya fuga de información entre train, validación y test, que el pipeline funcione con
  datos sintéticos, que el GMM propio dé lo mismo que scikit-learn partiendo de los mismos parámetros, que la
  pérdida de MCDSVDD sea la ecuación 5 del paper, que en el protocolo la clase anómala no se filtre al
  entrenamiento y que con una lista de features entren exactamente esas.
- **Lint.**

  ```bash
  uv run ruff check .
  ```

## Referencias

- Förster et al. (2021). The ALeRCE Alert Broker. *AJ* 161, 242.
- Pérez-Carrasco et al. (2023). Alert Classification for the ALeRCE Broker System: The Anomaly Detector.
  *AJ* 166, 151.
- Ruff et al. (2018). Deep One-Class Classification. *ICML*.
- Sánchez-Sáez et al. (2021). Alert Classification for the ALeRCE Broker System: The Light Curve Classifier.
  *AJ* 161, 141.
- Zong et al. (2018). Deep Autoencoding Gaussian Mixture Model for Unsupervised Anomaly Detection. *ICLR*.

## Convenciones del curso

- `CONTRIBUTING.md` viene de la plantilla del curso.
- Ramas `feat/*`, `fix/*`, `exp/*` o `docs/*`, y commits con formato Conventional Commits.
