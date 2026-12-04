# Manejo de datos de Sánchez-Sáez et al. (2021): resultados

Paper: *Alert Classification for the ALeRCE Broker System: The Light Curve Classifier* (AJ 161,
141). Objetivo: ver si su forma de manejar las features mejora el GMM y DAGMM.

## Qué hace el paper y qué se probó

- **No trabaja con ~30 features: usa 152.** La Tabla 5 lista las 30 más importantes de cada uno de
  sus cuatro clasificadores (top, transient, stochastic, periodic). Nuestras cinco clases son
  todas del nodo *Periodic*, así que se usó esa columna (`TOP30_PERIODICO_SANCHEZ_SAEZ` en
  `config.py`). Las 30 existen en nuestros datos: 24 ya estaban entre las 140 del pipeline y 6 son
  colores AllWISE (W1−W2, W2−W3, g−W2, g−W3, r−W2, r−W3), que el pipeline descartaba (17–22% de
  NaN).
- Otras decisiones del paper sobre los datos, probadas como variantes: el ranking de features con
  un random forest balanceado y faltantes = −999 (repetido con nuestro train: "top 30 propio"),
  la versión sin AllWISE (su sección 5.1.2), excluir la magnitud media y el −999 para faltantes
  (aquí un valor bajo el mínimo de cada feature, a una escala que la red puede usar).
- Su filtro (≥ 6 detecciones en g **o** en r) lo pasan las 8419 estrellas: no cambia nada.
- El clasificador jerárquico y el BRF no aplican: son clasificación supervisada.

Todas las variantes usan el preprocesamiento "actual" (log/arcsinh, recorte 1–99, mediana y
z-score ajustados en train) y cambian una sola cosa respecto de la base de 140 features.

## Clustering en validación (`clustering_validacion.csv`)

GMM = autoencoder (3 semillas) y GMM de 5 componentes (3 semillas) sobre su latente; DAGMM con
3 semillas. "Mejor" = semillas en que la variante supera a la base (pareadas).

| Variante | Features | GMM ARI | GMM NMI | Mejor | DAGMM ARI | DAGMM NMI | Mejor |
|---|---|---|---|---|---|---|---|
| base (140) | 140 | **0.315** | 0.354 | – | 0.039 | 0.095 | – |
| top 30 del paper | 30 | 0.169 | 0.242 | 0/9 | **0.169** | 0.275 | 3/3 |
| top 30 del paper sin WISE | 24 | 0.202 | 0.269 | 0/9 | 0.105 | 0.232 | 3/3 |
| 140 + WISE | 146 | 0.303 | 0.347 | 6/9 | 0.010 | 0.044 | 0/3 |
| top 30 propio (RF balanceado en train) | 30 | 0.286 | **0.366** | 3/9 | 0.152 | **0.309** | 3/3 |
| 140 sin magnitudes aparentes | 133 | **0.326** | 0.360 | 5/9 | 0.062 | 0.135 | 2/3 |
| top 30 del paper, NaN fuera de rango | 30 | 0.123 | 0.179 | 0/9 | 0.063 | 0.136 | 1/3 |

Un GMM directo sobre las 30 features, sin autoencoder, da ARI 0.12–0.16.

**En test** (`clustering_test.csv`, media de las mismas semillas):

| Variante | GMM ARI / NMI | DAGMM ARI / NMI |
|---|---|---|
| base (140) | **0.328 / 0.368** | 0.045 / 0.107 |
| top 30 del paper | 0.166 / 0.243 | **0.161** / 0.270 |
| top 30 propio | 0.284 / 0.369 | 0.144 / **0.299** |

Con la semilla 42, la base reproduce los números del README (GMM 0.330, DAGMM 0.023).

Qué separa DAGMM con las 30 del paper (test, semilla 42): usa 2 grupos. Uno tiene el 75% de las
LPV y el 26% de las CEP; el otro, el resto. Con las 140, casi todo cae en un solo grupo.

## Detección de anomalías: protocolo del paper (`comparacion_auroc.csv`, `protocolo_vs_base.csv`)

Una clase escondida, 5 folds, 25 corridas por variante. La base es la corrida guardada con 140
features (se verificó que el código actual la reproduce exacto en CEP, fold 0). En el "top 30
propio", el random forest elige las features en cada fold con el train de ese fold, que no tiene
la clase escondida.

AUROC promedio sobre las 5 clases:

| Detector | Base (140) | Top 30 del paper | Top 30 propio |
|---|---|---|---|
| MCDSVDD | **0.808** | 0.771 (p = 0.03, peor) | 0.780 |
| Autoencoder | 0.667 | 0.675 | 0.686 |
| GMM | 0.594 | **0.673** (24/25 folds mejor, p = 8·10⁻⁶) | 0.636 (16/25, p = 0.05) |
| DAGMM | 0.591 | 0.617 (15/25, p = 0.13) | 0.625 (18/25, p = 0.15) |

p = prueba de Wilcoxon pareada por fold.

Por clase escondida, GMM y DAGMM:

| Clase | GMM base | GMM top 30 paper | GMM top 30 propio | DAGMM base | DAGMM top 30 paper | DAGMM top 30 propio |
|---|---|---|---|---|---|---|
| CEP | 0.495 | **0.710** | 0.671 | 0.548 | 0.712 | **0.787** |
| DSCT | 0.454 | 0.535 | **0.550** | 0.412 | 0.412 | **0.473** |
| EB | **0.609** | 0.606 | 0.514 | **0.650** | 0.572 | 0.513 |
| LPV | 0.965 | **0.993** | 0.944 | 0.956 | **0.987** | 0.964 |
| RRL | 0.445 | **0.520** | 0.503 | 0.391 | **0.401** | 0.389 |

El random forest propio elige casi lo mismo que el paper: en los 25 folds entran los tres
períodos, los cuatro colores g−r y g−W2, g−W3, r−W2.

## Conclusión

- **Clustering con GMM: no mejora.** Las 30 del paper lo bajan de 0.315 a 0.169 en validación
  (0.328 → 0.166 en test). Ninguna otra variante lo mejora de forma consistente: sin magnitudes
  queda empatado (5 de 9 semillas). Las 140 se mantienen.
- **Clustering con DAGMM: mejora, pero sigue muy por debajo del GMM.** ARI en test 0.045 → 0.161,
  porque ahora separa las LPV del resto en vez de meter todo en un grupo.
- **GMM como detector de anomalías: mejora clara con las 30 del paper** (AUROC 0.594 → 0.673,
  mejor en 24 de 25 folds), sobre todo en CEP (0.50 → 0.71), DSCT y RRL. Con la selección propia,
  que no ve la clase escondida, la mejora es menor (0.636, p = 0.05). La lista del paper se eligió
  conociendo las cinco clases (en otros datos), así que parte de su ventaja puede venir de eso.
- **DAGMM como detector: mejora poco y no es significativo** (0.591 → 0.62).
- **MCDSVDD empeora** con 30 features (0.808 → 0.771; en LPV 0.80 → 0.70): no conviene cambiarle
  las features.
- Ninguna variante mejora la detección de EB.
- Los colores WISE ayudan al random forest (F1 0.917 → 0.926), pero no al GMM ni a DAGMM sobre las
  140. NaN fuera de rango (el −999 del paper) empeora todo, como el −1.1 de AnomalyALeRCE.

**Decisión final (opción A):** como el objetivo del proyecto es detectar anomalías, GMM y DAGMM
usan las 30 del paper y MCDSVDD y el autoencoder, las 140 (`FEATURES_GMM_DAGMM` en `config.py`),
todos con el preprocesamiento "actual" y la misma partición. El notebook arma la tabla del protocolo
con `protocolo_por_fold.csv`: MCDSVDD y autoencoder de `base_140`, GMM y DAGMM de
`top30_periodico`.

## Cómo se reproduce

```bash
uv run python scripts/experimentos/comparar_features_sanchez_saez.py                  # validación (~35 min)
uv run python scripts/experimentos/comparar_features_sanchez_saez.py --conjunto test \
    --variantes base_140 top30_periodico top30_propio                    # test (~15 min)
uv run python scripts/run_protocolo_mcdsvdd.py --features top30_periodico --con-gmm --con-dagmm
uv run python scripts/run_protocolo_mcdsvdd.py --features top30_propio --con-gmm --con-dagmm
```

Los dos protocolos tardan cerca de una hora cada uno. La base es
`run_protocolo_mcdsvdd.py --features pipeline --preprocesamiento actual --con-gmm --con-dagmm`.
Todo con PyTorch.
