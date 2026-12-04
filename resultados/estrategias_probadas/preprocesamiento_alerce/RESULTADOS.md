# Preprocesamiento del repositorio del paper (AnomalyALeRCE): resultados

## Qué se activó

`PREPROCESAMIENTO = "alerce"` en `config.py` (antes: el preprocesamiento "actual"). Lo usan
`preparar_conjuntos` (notebook, scripts) y el protocolo del paper. Sigue el flujo del repositorio
(`preprocessing/main.py`, `create_dataloaders.py`, `utils/normalize.py`, `utils/norm_scales.py`):

1. **Filtro de calidad:** solo estrellas con ≥ 6 detecciones en g y en r → 7180 de 8419 (85%).
   El filtro de flags (magnitudes corregidas, sin detecciones dudosas) no se activó: necesita
   `lcs.parquet` y deja solo el 31% de las estrellas. Sigue disponible con `--filtro completo`.
2. **Features: todas menos las prohibidas del repositorio → 154.** Corrección respecto de la
   versión anterior (121): el repositorio no descarta las no-detecciones ni los colores WISE (tienen
   rango en su tabla) ni nuestras 18 FEATURES_EXCLUIDAS. Se partía de nuestras 140 y por eso
   quedaban 121.
3. **Normalización:** rangos fijos de su tabla (con 4 errores corregidos: log al revés,
   PercentAmplitude, ExcessVar y SPM_beta/SPM_gamma), log, tanh y NaN = −1.1. Las tablas son
   idénticas a las del repositorio (verificado con un script).
4. Los lotes balanceados del repositorio quedan apagados: MCDSVDD ya balancea con la ecuación 5.

Se corrió con la reimplementación en NumPy (`scripts/experimentos/sin_pytorch/`). Como el repositorio filtra
estrellas (las mal observadas, que son las difíciles), se midió también el preprocesamiento
anterior sobre **las mismas estrellas filtradas**: es la comparación justa.

## Protocolo del paper (AUROC promedio sobre las 5 clases escondidas, 5 folds)

| Detector | Antes (todas las estrellas) | Antes, mismas estrellas filtradas | **Repositorio** |
|---|---|---|---|
| MCDSVDD | 0.803 | **0.827** | 0.807 |
| Autoencoder | 0.669 | 0.667 | **0.672** |
| GMM | 0.576 | 0.577 | **0.581** |
| VaDE | 0.660 | **0.660** | 0.616 |
| VaDE con clases | 0.660 | **0.661** | 0.640 |

Por clase (detalle en `comparacion_auroc.csv` y `comparacion_auprc.csv`): con el preprocesamiento
del repositorio MCDSVDD mejora en CEP (0.89 → 0.91) y RRL (0.84 → 0.85) y empeora en DSCT
(0.80 → 0.75), EB (0.82 → 0.79) y LPV (0.78 → 0.74). El GMM mejora en CEP (0.47 → 0.59) y empeora
en EB (0.62 → 0.52).

## Clustering en test, mismas estrellas filtradas (`clustering_mismas_estrellas.csv`)

| Modelo | ARI antes | ARI repositorio |
|---|---|---|
| GMM | **0.314** | 0.107 |
| MCDSVDD | **0.850** | 0.829 |

## Conclusión

- **El preprocesamiento del repositorio no mejora los resultados**: a igualdad de estrellas, iguala
  (autoencoder, GMM como detector) o empeora (MCDSVDD −0.02, VaDE −0.04, GMM como clustering
  0.31 → 0.11).
- Lo que sí ayuda es **el filtro de calidad**: con las mismas normalizaciones de antes, MCDSVDD sube
  de 0.803 a 0.827 solo por quitar las estrellas mal observadas. Pero eso mide sobre estrellas más
  fáciles, no es un mejor modelo.
- Motivo probable: los rangos fijos del repositorio están pensados para todas las clases de ALeRCE
  (transientes, estocásticas y periódicas). Con solo estrellas periódicas, 14 de las 154 features
  quedan fuera de rango en más de la mitad de las estrellas (las SPM, que modelan supernovas, y los
  conteos de no-detecciones), y tanh las aplana.
- Volver al preprocesamiento anterior es cambiar una línea: `PREPROCESAMIENTO = "actual"`.
