# Clustering y anomalías en curvas de luz de estrellas periódicas

Proyecto del curso EL4106 Inteligencia Computacional, grupo 5B (Gabriel Fonseca y Tomás Olave).

Se usan las features de ALeRCE-ZTF de 8419 estrellas periódicas de cinco clases (CEP, DSCT, EB, LPV y RRL).
De las 178 features entran 140 (ver "Preprocesamiento" más abajo), que se preprocesan; un autoencoder las
comprime a un espacio latente de 10 dimensiones y sobre
ese espacio se agrupa con una mezcla de gaussianas (GMM, sin etiquetas) y con Multi-Class Deep SVDD
(MCDSVDD, con etiquetas). Después se revisan las curvas de luz de los prototipos y outliers de cada grupo,
los objetos que quedan entre dos componentes y los sub-clusters dentro de cada clase.

## Qué se entrega

| Ruta | Contenido |
|---|---|
| `notebooks/Datos_iniciales.ipynb` | Exploración de los datos: datos faltantes, escalas, descarte de features, transformaciones y UMAP |
| `notebooks/detector_anomalias.ipynb` | Notebook principal: modelos, métricas, importancia de features y análisis de curvas de luz |
| `src/ic_project/` | Implementación: carga de datos, preprocesamiento, autoencoder, MCDSVDD, GMM, métricas y figuras |
| `scripts/run_detector_anomalias.py` | Corre el pipeline del notebook desde la terminal, sin abrir Jupyter (ver más abajo) |
| `scripts/comparar_gmm.py` | Valida el GMM propio contra el de scikit-learn sobre el latente real |
| `scripts/run_dagmm.py` | Entrena DAGMM (autoencoder y GMM juntos, `src/ic_project/dagmm.py`) y lo compara con el pipeline actual |
| `scripts/run_protocolo_mcdsvdd.py` | Evalúa MCDSVDD con el protocolo del paper: cada clase como anomalía, AUROC en 5 folds (`src/ic_project/protocolo.py`) |
| `scripts/run_gmm_mejorado.py` | Compara en test el GMM sin etiquetas con el GMM por clase y VaDE (ARI, NMI, F1) |
| `scripts/comparar_preprocesamiento.py` | Compara variantes de preprocesamiento en validación (pasos 1 a 7, ver "Preprocesamiento") |
| `scripts/comparar_features_sanchez_saez.py` | Prueba el manejo de features de Sánchez-Sáez et al. (2021) con el GMM y DAGMM (paso 9) |
| `tests/` | Pruebas automáticas |
| `presentacion/` | Fuente LaTeX de la presentación y el script que genera sus figuras |
| `data/raw/` | Lugar donde van los datos (no están en el repositorio) |

## Cómo revisarlo

Los notebooks se entregan con sus resultados guardados, así que se pueden leer sin ejecutarlos. Orden sugerido:

1. `notebooks/Datos_iniciales.ipynb`. Muestra por qué se descartan 20 de las 178 features (no-detecciones y
   colores WISE), por qué el período va en escala logarítmica y que sin preprocesar una sola feature domina
   las distancias.
2. `notebooks/detector_anomalias.ipynb`, en este orden:
   - partición 70/15/15 estratificada, con recorte, imputación y escala z-score ajustados solo en train;
   - autoencoder con cuello de 10 dimensiones;
   - GMM de 5 componentes y MCDSVDD entrenado con el protocolo del paper, con ARI, NMI, silhouette y
     Davies-Bouldin en test;
   - qué features importan, con un random forest y la comparación entre 158 y 178 features;
   - análisis cualitativo del GMM: prototipos, outliers, objetos entre dos componentes y sub-clusters;
   - prototipos de MCDSVDD;
   - detección, caracterización y visualización de anomalías con MCDSVDD (`src/ic_project/anomalias.py`):
     umbral por centro calibrado con validación (percentil `PERCENTIL_ANOMALIA` = 99), categorías
     "candidato", "otra clase" y "posible error de datos", y las features en que cada anomalía se aleja de
     su clase;
   - los cuatro detectores (MCDSVDD, autoencoder, GMM y DAGMM) con el protocolo del paper (una clase fuera,
     AUROC).
3. `src/ic_project/`, si se quiere ver la implementación. Los archivos principales son
   `preprocesamiento.py` (el preprocesador se ajusta solo con train), `modelos.py` (autoencoder y MCDSVDD),
   `gmm.py` (mezcla de gaussianas con EM, implementación propia sin scikit-learn) y `cualitativo.py`
   (prototipos y outliers).

### GMM propio

`src/ic_project/gmm.py` implementa la mezcla de gaussianas de covarianza completa solo con NumPy:
inicialización con k-means++, pasos E y M de EM, criterio de convergencia, log-verosimilitud de cada objeto
y BIC. Conserva la interfaz de `sklearn.mixture.GaussianMixture` (`fit`, `predict`, `predict_proba`,
`score_samples`, `bic`, `means_`, `precisions_`), así que el resto del código no cambia.

Se validó contra scikit-learn (`tests/test_gmm.py` y `scripts/comparar_gmm.py`). Partiendo de los mismos
parámetros iniciales, los dos llegan a los mismos parámetros con diferencias de 1e-15 y en las mismas
iteraciones. Cada uno con su propia inicialización (k-means++ propio contra el KMeans de scikit-learn) pueden
terminar en óptimos locales distintos: con el latente de 10 dimensiones llegan a soluciones con casi la misma
log-verosimilitud (−12.6603 y −12.6606 por objeto) pero ARI distinto en test (0.28 y 0.19). EM maximiza la
verosimilitud, no el acuerdo con las clases, así que el ARI del GMM depende de la inicialización.

### MCDSVDD con el protocolo del paper

`modelos.entrenar_mcdsvdd` sigue a Pérez-Carrasco et al. (2023, sección 3) y a su código
([AnomalyALeRCE](https://github.com/mperezcarrasco/AnomalyALeRCE)): el encoder parte del autoencoder
preentrenado, los centros son la media del latente de cada clase y se minimiza la ecuación 5 (distancia media
dentro de cada clase, sumada sobre las clases, así que cada clase pesa lo mismo) con weight decay
λ = 0.5·10⁻⁶. Adam con lr 1e-4, batch 1024 y early stopping con paciencia 100 sobre la pérdida de validación.

`protocolo.py` implementa la evaluación de la sección 4: 80/20 estratificado, 5 folds dentro del 80%, cada
clase se saca del entrenamiento y se busca en un test con 10% de anomalías. AUROC en test, media ± desviación
sobre los 5 folds (`scripts/run_protocolo_mcdsvdd.py`, unos 30 minutos):

| Clase como anomalía | MCDSVDD | MCDSVDD en el paper | Autoencoder | Autoencoder en el paper |
|---|---|---|---|---|
| CEP | 0.855 ± 0.024 | 0.858 | 0.611 | 0.564 |
| DSCT | 0.768 ± 0.039 | 0.819 | 0.567 | 0.367 |
| EB | 0.784 ± 0.023 | 0.945 | 0.712 | 0.864 |
| LPV | 0.793 ± 0.018 | 0.953 | 0.968 | 0.996 |
| RRL | 0.803 ± 0.022 | 0.953 | 0.438 | 0.907 |

Como en el paper, MCDSVDD es mejor que el autoencoder para CEP, DSCT, EB y RRL, y el autoencoder es mejor
para LPV. La comparación con el paper no es directa: usan otros datos, escalan las features a [0, 1] y el
latente es más grande (aquí `Z_DIM = 10`, elegido para el GMM).

Los cuatro detectores con el mismo protocolo y las 140 features del pipeline
(`run_protocolo_mcdsvdd.py --features pipeline --con-gmm --con-dagmm`, cerca de una hora). El puntaje del GMM
es −log-verosimilitud sobre el latente del autoencoder y el de DAGMM es su energía:

| Clase como anomalía | MCDSVDD | Autoencoder | GMM | DAGMM |
|---|---|---|---|---|
| CEP | 0.860 | 0.624 | 0.495 | 0.548 |
| DSCT | 0.740 | 0.572 | 0.454 | 0.412 |
| EB | 0.812 | 0.734 | 0.609 | 0.650 |
| LPV | 0.799 | 0.969 | 0.965 | 0.956 |
| RRL | 0.827 | 0.436 | 0.445 | 0.391 |

### GMM mejorado: GMM por clase y VaDE

El GMM y DAGMM no usan las clases. En el latente del autoencoder las clases se pisan, así que cuando se
esconde CEP, DSCT o RRL esas estrellas caen en zonas densas compartidas con las clases conocidas y los dos
detectores las ven normales (AUROC bajo 0.5 en la tabla de arriba). MCDSVDD sí usa las clases y por eso
gana. Para comparar en igualdad de condiciones se agregaron dos modelos con mezclas de gaussianas que
también usan las clases:

- **GMM por clase** (`src/ic_project/gmm_clase.py`, solo NumPy). Un GMM (`gmm.py`) por cada clase
  conocida, con su número de componentes elegido por BIC entre 1 y `K_MAX_GMM_CLASE = 4`. Puntaje de
  anomalía: −max_c log p(z | c), o sea, qué tan mal explica a la estrella la clase que mejor la explica.
  Es el análogo probabilístico de MCDSVDD: en vez de la distancia euclidiana al centro más cercano usa la
  covarianza de cada clase y puede tener más de un centro por clase. Se prueba sobre el latente del
  autoencoder y sobre el de MCDSVDD. También clasifica (clase de máxima posterior).
- **VaDE** (`src/ic_project/vade.py`). Autoencoder variacional cuyo prior es una mezcla de gaussianas
  (Jiang et al. 2017). Es el modelo con GMM que trae el repositorio del paper
  ([AnomalyALeRCE](https://github.com/mperezcarrasco/AnomalyALeRCE), `src/models/VaDE.py`), que quedó
  incompleto: usa un atributo que no existe (`self.VaDE`), no tiene puntaje de anomalía y `build_network`
  no lo acepta. Aquí está completo, con gamma en logaritmos (el original da 0/0 por underflow), pi con
  softmax y el error de reconstrucción sumado sobre features. Parte del autoencoder del proyecto y de un
  GMM sobre su latente. Hay una versión sin clases (`N_COMPONENTES_GMM` componentes) y otra con un
  componente por clase. Puntaje: −ELBO.

Los dos se miden con el mismo protocolo del paper, y ahora el protocolo guarda también el AUPRC de
todos los detectores (al azar da 0.1, la fracción de anomalías en TS2):

```bash
uv run python scripts/run_protocolo_mcdsvdd.py --features pipeline --con-gmm --con-gmm-clase --con-vade
uv run python scripts/run_gmm_mejorado.py   # clustering en test
```

Resultados (detalle en `resultados_gmm_mejorado/RESULTADOS.md`, corridos con la reimplementación en
NumPy de `scripts/sin_pytorch/`): el GMM por clase sobre el latente de MCDSVDD sube el AUROC promedio del
GMM de 0.576 a 0.797 (MCDSVDD: 0.803), tiene el mejor AUPRC promedio (0.317) y le gana a MCDSVDD en LPV
(0.894 contra 0.773). En clustering llega a ARI 0.772 (MCDSVDD 0.774, GMM 0.297). VaDE se comporta como el
autoencoder (AUROC 0.660). Con PyTorch, los mismos experimentos se ven en la sección 18 del notebook.

### Hiperparámetros

Están en `src/ic_project/config.py` y los usan el notebook y los scripts. Se eligieron con el conjunto de
**validación**, nunca con test:

| Constante | Valor | Cómo se eligió |
|---|---|---|
| `Z_DIM` | 10 | Se probaron 4, 6, 8, 10, 12 y 16 con 3 semillas. Con 10, el ARI del GMM en validación fue 0.264 ± 0.028 (3 semillas del autoencoder × 8 del GMM), contra 0.216 ± 0.018 con 8, y MCDSVDD también quedó mejor (ARI 0.80 contra 0.79). |
| `N_COMPONENTES_GMM` | 5 | Se probaron 5, 8, 10, 12 y 15 con `Z_DIM = 10`. El ARI baja al agregar componentes (0.27 con 5, 0.24 con 10). |
| `K_MAX_GMM_CLASE` | 4 | Máximo de componentes por clase del GMM por clase; el número de cada clase lo elige BIC en train. Un K solo se prueba si la clase tiene al menos tantas estrellas como parámetros libres. |
| `EPOCAS_VADE` | 300 | Tope; VaDE para con early stopping (paciencia 30) sobre −ELBO de validación. |
| `EPOCAS_AE` | 100 | Es un tope. El early stopping con validación paró entre las épocas 28 y 64. |
| `FEATURES_EXCLUIDAS` | 18 features | Ver "Preprocesamiento". Con ellas fuera quedan 140. |

La semilla (42) no se ajusta: elegir la semilla que da mejor resultado es ajustar al azar. `Z_DIM` y
`N_COMPONENTES_GMM` se eligieron con las 158 features, antes de excluir las 18.

### Preprocesamiento

`scripts/comparar_preprocesamiento.py --paso N` compara variantes en **validación** (3 semillas del
autoencoder × 3 del GMM; ARI y NMI del GMM, F1 de un random forest y ARI de MCDSVDD):

| Paso | Qué se probó | Resultado |
|---|---|---|
| 1 | Quitar features de observación (muestreo, posición, magnitud aparente, SPM) | ninguna variante mejora |
| 2 | Imputación: KNN, iterativa, indicadores de faltante | ninguna mejora el GMM; KNN limpia los sub-clusters |
| 3 | Quitar redundancia, unificar bandas g y r, PCA con whitening | ninguna mejora; quitar redundancia empeora |
| 4 | Filtrar objetos como el paper (≥ 6 detecciones en g y r) | mejora solo porque se evalúa sobre objetos más fáciles |
| 5 | Quitar features con mucho NaN y poca importancia hasta 140/130/120 | **140 se adopta**: con 5 semillas, ARI 0.262 → 0.284 y NMI 0.307 → 0.339 |
| 6 | Recorte: sin recorte, percentiles 1/2.5/5, Tukey 1.5 y 3 IQR | el actual (percentiles 1 y 99) es el mejor |
| 7 | Escala: z-score, robusta, min-max, cuantiles a normal, Yeo-Johnson | el actual (z-score) es el mejor |
| 8 | Preprocesamiento de AnomalyALeRCE, parte por parte (`scripts/comparar_preprocesamiento_alerce.py`, notebook 8.4): filtro de calidad, features prohibidas, normalización con rangos fijos + log + tanh y NaN = −1.1, lotes balanceados, y todo junto | **ninguna parte mejora el GMM**, y en DAGMM ninguna mejora a la vez ARI y NMI; todo junto: ARI del GMM 0.297 → 0.127 |
| 9 | Features de Sánchez-Sáez et al. (2021): las 30 de su Tabla 5 (columna Periodic), con y sin AllWISE, 140 + AllWISE, 30 elegidas con un random forest balanceado, sin magnitudes, NaN fuera de rango (`scripts/comparar_features_sanchez_saez.py`) | el clustering del GMM **no mejora**; DAGMM sí (ARI en test 0.045 → 0.161) y el **GMM como detector de anomalías sí** (AUROC 0.594 → 0.673). Ver la sección siguiente |

**Preprocesamiento activo: "actual"** (`PREPROCESAMIENTO = "actual"` en `config.py`): 140 features,
log/arcsinh, recorte en percentiles 1 y 99, imputación con la mediana y z-score, todo ajustado en train y
sin filtrar estrellas. GMM y DAGMM usan además solo las 30 features de Sánchez-Sáez et al. (ver la sección
siguiente). El preprocesamiento del repositorio AnomalyALeRCE (`PREPROCESAMIENTO = "alerce"`,
`src/ic_project/preprocesamiento_alerce.py`: filtro de ≥ 6 detecciones en g y r, 154 features, rangos fijos
de su tabla, log, tanh y NaN = −1.1, lotes balanceados opcionales) se probó y quedó solo como opción.

Resultado (detalle en `resultados_preprocesamiento_alerce/RESULTADOS.md`, corrido con la versión en NumPy
de `scripts/sin_pytorch/`): **a igualdad de estrellas, el preprocesamiento del repositorio no mejora**.
AUROC promedio del protocolo, anterior → repositorio: MCDSVDD 0.827 → 0.807, autoencoder 0.667 → 0.672,
GMM 0.577 → 0.581, VaDE 0.660 → 0.616; ARI en test: GMM 0.314 → 0.107, MCDSVDD 0.850 → 0.829. Lo que
sube los números es el filtro (MCDSVDD 0.803 → 0.827 con el preprocesamiento anterior), porque deja las
estrellas más fáciles. Sus rangos están pensados para todas las clases de ALeRCE: con estrellas
periódicas, 14 de las 154 features quedan fuera de rango en más de la mitad de los objetos.

El paso 8 (antes de activarlo): La comparación del paso 8 se corrió reducida (8 de las 10 variantes, 1
semilla del autoencoder × 3 del GMM, DAGMM con 1 semilla y 100 épocas), por tiempo. Faltan
`alerce_repo_mediana` y `repo_adaptado`, así que el efecto de NaN = −1.1 no está separado del de la escala.

Las 18 excluidas (`FEATURES_EXCLUIDAS`) son las versiones de la banda r de features poco importantes, los
`MHPS_PN_flag`, `delta_period_r` y `SPM_chi_r`. El protocolo de MCDSVDD (`protocolo.py`) sigue usando las
158 features, porque replica al paper.

Resultados principales en test (notebook, semilla 42; GMM y DAGMM con las 30 del paper):

| Modelo | Features | ARI | NMI |
|---|---|---|---|
| GMM | 30 | 0.247 | 0.337 |
| DAGMM | 30 | 0.159 | 0.265 |
| MCDSVDD | 140 | 0.775 | 0.724 |

Con las 140 features el GMM daba 0.330 / 0.372 y DAGMM 0.023 / 0.085; con las 158, GMM 0.284 / 0.316
y MCDSVDD 0.770 / 0.714.

### Features de Sánchez-Sáez et al. (2021)

El clasificador de curvas de luz de ALeRCE (AJ 161, 141) usa 152 features. Su Tabla 5 lista las 30
más importantes de cada clasificador, y la columna *Periodic* corresponde a nuestras clases
(`TOP30_PERIODICO_SANCHEZ_SAEZ` en `config.py`): 24 ya estaban entre las 140 y 6 son colores
AllWISE que el pipeline descartaba. `preparar_conjuntos(..., columnas=...)` y
`run_protocolo_mcdsvdd.py --features top30_periodico | top30_propio` usan una lista de features
elegida con el preprocesamiento "actual". En `top30_propio`, un random forest balanceado
(`importancia.ranking_balanceado`) elige las 30 en cada fold sin ver la clase escondida.
Detalle en `resultados_features_sanchez_saez/RESULTADOS.md`:

| | Base (140) | Top 30 del paper | Top 30 propio |
|---|---|---|---|
| GMM, ARI en test | **0.328** | 0.166 | 0.284 |
| DAGMM, ARI en test | 0.045 | **0.161** | 0.144 |
| GMM, AUROC del protocolo | 0.594 | **0.673** (24/25 folds) | 0.636 |
| DAGMM, AUROC del protocolo | 0.591 | 0.617 (no significativo) | 0.625 |
| MCDSVDD, AUROC del protocolo | **0.808** | 0.771 | 0.780 |

Las 30 del paper mejoran al GMM como detector de anomalías (sobre todo CEP: 0.50 → 0.71) y a
DAGMM como clustering (separa las LPV del resto), pero empeoran el clustering del GMM y a MCDSVDD.

**Decisión (opción A, `FEATURES_GMM_DAGMM` en `config.py`):** como el objetivo es detectar anomalías,
GMM y DAGMM usan las 30 del paper y MCDSVDD y el autoencoder, las 140. Todos con el preprocesamiento
"actual" y la misma partición. El notebook y `scripts/run_detector_anomalias.py` lo aplican.

### Detección de anomalías con todos los modelos y ranking (notebook 16.4 y 19)

Siete detectores con el mismo esquema (anomalía si el puntaje supera el percentil 99 de validación;
MCDSVDD con umbral por centro): MCDSVDD, GMM y DAGMM (nuestros) y GMM por clase sobre el latente del
autoencoder y de MCDSVDD, VaDE y VaDE con clases (de Tomás). En test (semilla 42):

| Detector | AUROC protocolo | Anomalías | Clases de sus anomalías |
|---|---|---|---|
| MCDSVDD | 0.808 | 17 | EB 7, LPV 6, CEP 2, DSCT 2 |
| GMM por clase (MCDSVDD) | 0.797 | 14 | LPV 9, EB 2, otras 3 |
| VaDE / VaDE con clases | 0.660 / 0.660 | 19 / 16 | LPV 13 / 11, el resto EB, CEP y RRL |
| GMM por clase (AE) | 0.607 | 8 | LPV 7, EB 1 |
| GMM (30 features) | 0.673 | 10 | LPV 8, EB 1, RRL 1 |
| DAGMM (30 features) | 0.617 | 17 | LPV 14, CEP 2, EB 1 |

El AUROC de MCDSVDD, GMM y DAGMM es de nuestras corridas del protocolo (PyTorch; MCDSVDD con 140
features, GMM y DAGMM con 30) y el de los otros cuatro, de la corrida de Tomás (NumPy, 140 features).

Hay dos familias que casi no coinciden: los detectores sobre el latente de MCDSVDD (MCDSVDD y GMM por
clase sobre ese latente; Jaccard 0.29, Spearman 0.82) y los que dependen del autoencoder (GMM, DAGMM,
GMM por clase AE y VaDE; Spearman 0.77-0.99 entre ellos y 0.08-0.21 con MCDSVDD). El ranking final
ordena por voto ponderado (suma de AUROC − 0.5 de los detectores que marcan la estrella) y desempata con
el promedio ponderado de los percentiles de cada detector.

## Instalación

Requiere Python 3.11 o superior y [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --dev
```

Esto crea el entorno `.venv` con las versiones exactas de `uv.lock`. Para los notebooks, usar ese entorno
como kernel.

## Datos

Los datos no están en el repositorio porque pesan cerca de 590 MB (el `.gitignore` excluye los `.parquet`).
Hay que copiar estos tres archivos en `data/raw/`:

| Archivo | Contenido |
|---|---|
| `oids.parquet` | Clase ALeRCE de 9829 objetos |
| `features.parquet` | 178 features de 8419 objetos |
| `lcs.parquet` | Detecciones de las curvas de luz (5189550 filas) |

Los notebooks buscan los datos en `data/raw/` tanto si se abren desde `notebooks/` como desde la raíz del
repositorio.

## Cómo ejecutar

- **Notebooks.** Ejecutar `notebooks/detector_anomalias.ipynb` de principio a fin toma unos 5 minutos en CPU (la
  búsqueda del random forest es lo más lento). Todas las semillas son 42.
- **Pruebas.**

  ```bash
  uv run pytest -q
  ```

  Verifican que no haya fuga de información entre train, val y test, que el pipeline funcione con datos
  sintéticos, que el GMM propio dé lo mismo que scikit-learn partiendo de los mismos parámetros, que la
  pérdida de MCDSVDD sea la ecuación 5 del paper, que en el protocolo la clase anómala no se filtre al
  entrenamiento, que el GMM por clase elija el número correcto de componentes y detecte una clase
  escondida que el GMM sin etiquetas no ve, que los términos de la ELBO de VaDE sean las KL entre
  gaussianas, y que con una lista de features entren exactamente esas y su selección en el
  protocolo no vea la clase escondida.
- **Lint.**

  ```bash
  uv run ruff check .
  ```

- **Script.**

  ```bash
  uv run python scripts/run_detector_anomalias.py
  ```

  Hace lo mismo que la primera parte de `notebooks/detector_anomalias.ipynb` (autoencoder y MCDSVDD con las
  140 features, GMM sobre el latente de otro autoencoder con las 30 del paper, e importancia de features) y entrega las mismas métricas en test. Guarda en
  `results/` las figuras, `metricas_test.csv`, `resumen_detector_anomalias.json` y los modelos entrenados. Con
  `--sin-balancear` MCDSVDD promedia sobre objetos en vez de usar la ecuación 5. El análisis de curvas de
  luz (prototipos, outliers y sub-clusters) está solo en el notebook.

## Convenciones del curso

- El `Makefile` y `CONTRIBUTING.md` vienen de la plantilla del curso. En este proyecto se usan los comandos
  con `uv` de arriba.
- Ramas `feat/*`, `fix/*`, `exp/*` o `docs/*`, y commits con formato Conventional Commits.
