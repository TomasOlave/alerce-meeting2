"""Rutas, colores y semillas del proyecto."""

from __future__ import annotations

from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
DATOS_CRUDOS = RAIZ / "data" / "raw"
DATOS_PROCESADOS = RAIZ / "data" / "processed"
# results/: salidas de los scripts en este computador (no van al repositorio).
# resultados/: lo que sí va al repositorio. principal/ tiene el protocolo del detector final y
# estrategias_probadas/ los resultados de lo que se probó y no se adoptó.
RESULTADOS = RAIZ / "results"
RESULTADOS_PRINCIPAL = RAIZ / "resultados" / "principal"
RESULTADOS_ESTRATEGIAS = RAIZ / "resultados" / "estrategias_probadas"

ARCHIVO_FEATURES = "features.parquet"
ARCHIVO_LCS = "lcs.parquet"
ARCHIVO_OIDS = "oids.parquet"

SEMILLA = 42
PROPORCION_VAL = 0.15
PROPORCION_TEST = 0.15

# Autoencoder. Z_DIM es la dimensión del latente; la comparten el autoencoder, MCDSVDD (que parte
# de su encoder) y el GMM. Se eligió con VALIDACIÓN entre 4, 6, 8, 10, 12 y 16, con 3 semillas cada
# uno: 10 dio el mejor ARI del GMM (0.27 contra 0.22 con 8) y también el mejor de MCDSVDD.
# EPOCAS_AE es solo un tope: el early stopping con validación decide cuándo parar (paró entre las
# épocas 28 y 64 en la búsqueda).
Z_DIM = 10
EPOCAS_AE = 100

# Componentes del GMM sobre el latente. Se eligió con VALIDACIÓN entre 5, 8, 10, 12 y 15 (con
# Z_DIM = 10 y 3 semillas): el ARI baja al agregar componentes (0.27 con 5, 0.24 con 10).
N_COMPONENTES_GMM = 5

# Preprocesamiento de los modelos: "actual" (140 features, log/arcsinh, recorte 1-99, mediana y
# z-score, todo ajustado en train). "alerce" es el del repositorio del paper (AnomalyALeRCE,
# preprocesamiento_alerce.py: filtro de >= 6 detecciones en g y en r, 154 features, rangos fijos
# de su tabla + log + tanh y NaN = -1.1); se probó y no mejoró a ningún modelo a igualdad de
# estrellas (resultados_preprocesamiento_alerce/), así que queda solo como opción.
PREPROCESAMIENTO = "actual"

# Detección de anomalías con MCDSVDD (anomalias.py): un objeto es anómalo si su distancia al
# centro más cercano supera este percentil de las distancias de VALIDACIÓN de ese mismo centro.
PERCENTIL_ANOMALIA = 99

COLORES_CLASE = {
    "CEP": "steelblue",
    "DSCT": "chocolate",
    "EB": "mediumseagreen",
    "LPV": "indianred",
    "RRL": "magenta",
}

# Features que se excluyen además de las 20 descartadas (no-detecciones y WISE): quedan 140.
# Se eligieron solo con train (scripts/comparar_preprocesamiento.py --paso 5): primero las de
# NaN >= 8.5% que están en la mitad menos importante de un random forest, después las de menor
# importancia. En validación, con 5 semillas del autoencoder x 3 del GMM, subieron el ARI del GMM
# de 0.262 a 0.284 y el NMI de 0.307 a 0.339 (el NMI mejoró en las 5 semillas).
FEATURES_EXCLUIDAS = (
    "MHPS_PN_flag_g", "MHPS_PN_flag_r", "Pvar_r", "PairSlopeTrend_r", "AndersonDarling_r",
    "LinearTrend_r", "delta_period_r", "SmallKurtosis_r", "Eta_e_r", "StetsonK_r", "Q31_r",
    "MedianBRP_r", "MedianAbsDev_r", "SPM_chi_r", "Beyond1Std_r", "Std_r", "Con_r", "Mean_r",
)

# Sánchez-Sáez et al. (2021, AJ 161, 141), clasificador de curvas de luz de ALeRCE. El modelo usa
# 152 features, pero la Tabla 5 lista las 30 más importantes de cada uno de sus clasificadores. La
# columna "Periodic" es la que separa nuestras clases (LPV, E, DSCT, RRL, CEP y Periodic-Other).
# Nombres del paper -> nuestros: sufijo _1 -> _g, _2 -> _r; (g-r)_x -> g-r_x_g_r. En el orden del
# ranking. Seis son colores AllWISE, que el pipeline descarta (columnas_a_descartar).
COLUMNAS_WISE = ("W1-W2", "W2-W3", "g-W2", "g-W3", "r-W2", "r-W3")
TOP30_PERIODICO_SANCHEZ_SAEZ = (
    "Multiband_period_g_r", "g-W2", "r-W2", "g-r_max_corr_g_r", "g-W3", "g-r_mean_g_r",
    "g-r_max_g_r", "GP_DRW_tau_g", "g-r_mean_corr_g_r", "IAR_phi_g", "Amplitude_g", "ExcessVar_g",
    "delta_mag_fid_g", "Meanvariance_g", "r-W3", "Std_g", "GP_DRW_sigma_g", "GP_DRW_tau_r",
    "PercentAmplitude_g", "W1-W2", "W2-W3", "SF_ML_amplitude_g", "SPM_A_g", "Gskew_g", "Q31_g",
    "Autocor_length_g", "IAR_phi_r", "SF_ML_gamma_g", "Amplitude_r", "delta_mag_fid_r",
)

# Datos de cada modelo en el detector final (opción A). Todos con el preprocesamiento "actual" y la
# misma partición:
# - MCDSVDD y el autoencoder: las 140 features. AUROC del protocolo del paper 0.808 (MCDSVDD); con
#   las 30 del paper baja a 0.771.
# - GMM y DAGMM: las 30 del paper. AUROC del protocolo: GMM 0.594 -> 0.673 (mejor en 24 de 25
#   folds), DAGMM 0.591 -> 0.617. Costo: el clustering del GMM baja (ARI en test 0.33 -> 0.17).
# Detalle en resultados_features_sanchez_saez/RESULTADOS.md.
FEATURES_GMM_DAGMM = TOP30_PERIODICO_SANCHEZ_SAEZ

COLUMNAS_PERIODO = ("Period_band_g", "Period_band_r", "Multiband_period_g_r")
COLUMNAS_COLOR = (
    "g-r_mean_g_r",
    "g-r_mean_corr_g_r",
    "g-r_max_g_r",
    "g-r_max_corr_g_r",
)
# Variante con solo periodo y color g-r (preparar_conjuntos con solo_periodo_color=True).
# El notebook y el script usan las 140 features (sin las descartadas ni FEATURES_EXCLUIDAS).
COLUMNAS_MODELO = COLUMNAS_PERIODO + COLUMNAS_COLOR
COLUMNAS_ARCSINH = ("MHPS_ratio_g", "MHPS_ratio_r")
COLUMNAS_MAGNITUD_LC = (
    "magpsf_corr",
    "mag_corr",
    "magpsf",
    "magap",
    "mag",
)


def generador(semilla: int | None = None) -> np.random.Generator:
    """Devuelve un generador NumPy determinista."""
    return np.random.default_rng(SEMILLA if semilla is None else semilla)
