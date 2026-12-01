"""Preprocesamiento del repositorio del paper (AnomalyALeRCE), adaptado a nuestros datos.

Pérez-Carrasco et al. (2023), https://github.com/mperezcarrasco/AnomalyALeRCE:
src/preprocessing/main.py, src/preprocessing/data_utils.py, src/utils/normalize.py,
src/utils/norm_scales.py y src/preprocessing/create_dataloaders.py. Tiene cuatro partes:

1. Filtro de calidad de objetos (main.py y flag_data): al menos 6 detecciones en g y en r, y, para
   las fuentes periódicas, todas las magnitudes corregidas y ninguna detección dudosa en cada
   banda. Aquí: `filtro_calidad` (usa filtro_detecciones y filtro_flags de protocolo.py).
2. Features prohibidas (`banned_features` de normalize.py): magnitudes aparentes, conteos de
   detecciones, MHPS_non_zero, iqr, delta_mjd_fid, WISE, etc. Aquí: `FEATURES_PROHIBIDAS`, con los
   sufijos del repositorio (_1, _2) traducidos a los nuestros (_g, _r).
3. Normalización a mano (`HandcraftedFeaturePreprocessor`): cada tipo de feature tiene un rango
   fijo [mín, máx] elegido por los autores (no se ajusta con los datos). Algunas pasan antes por
   log, o por un recorte inferior y log. Después
       x' = tanh((x - mín) / (máx - mín) - 0.5),
   que deja el rango en (-0.46, 0.46) y comprime suavemente lo que cae fuera, y los NaN pasan a
   -1.1 (un valor fuera de ese intervalo, en vez de imputarlos). Aquí: `PreprocesadorALeRCE`.
4. Lotes balanceados por clase al entrenar (`weighted_sampler`): cada objeto se muestrea con
   probabilidad 1 / (tamaño de su clase). Aquí: `pesos_balanceados` y el argumento
   `clases_balanceo` de entrenar_autoencoder y entrenar_dagmm.

Adaptaciones a nuestros datos (y dos errores del código original que no se copian):
- Nombres: la tabla de rangos busca la clave como substring del nombre de la feature y se queda
  con la primera; así `PercentAmplitude` cae en el rango de `Amplitude` ([0, 2.4] en vez de
  [0, 0.2]). Aquí se usa la clave más larga que calce (la más específica).
- En las features con log, el código original solo aplica el log si el mínimo de la columna es
  <= 0 (la condición está al revés) y, si no, usa el rango de la feature anterior. Aquí se hace lo
  que dicen sus comentarios: log a todas ("Usar log sobre ...") y el rango en escala log.
  Los valores <= 0 quedan en -inf antes de tanh, o sea en -1: debajo del rango, no faltantes.
- `PPE_g_r` es la feature que el repositorio renombra `Period_fit`; `Period_band_g/r` no está en
  su tabla y usa el rango y el log de `Multiband_period` (es la misma magnitud física).
- Las features que no tienen rango en su tabla (solo pasa con las prohibidas, si se dejan) usan
  como rango los percentiles 1 y 99 de train.
- Dos rangos de su tabla están mal (CORRECCIONES): ExcessVar tiene mínimo -5e5 en vez de -5e-5
  (con eso la feature queda constante) y los rangos de SPM_beta y SPM_gamma están intercambiados
  (en nuestros datos el 100% de SPM_beta cae bajo su rango y el 100% de SPM_gamma sobre el suyo).
- Sus rangos están pensados para todas las clases de ALeRCE; con nuestras estrellas periódicas
  varias features de transientes (SPM_chi, SPM_tau_rise, SPM_A, n_non_det_after) quedan
  saturadas en más de la mitad de los objetos. Por eso `PreprocesadorALeRCE(rangos="train")`
  aplica la misma fórmula con rangos sacados de nuestro train (percentiles 1 y 99, en escala log
  donde corresponde): es la versión adaptada a nuestros datos.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# src/utils/norm_scales.py del repositorio: rango [mín, máx] de cada tipo de feature.
ESCALAS_REPOSITORIO = {
    "SPM_A": (0.05, 2.0), "SPM_beta": (1.0, 65.0), "SPM_chi": (0.0, 2.0), "SPM_gamma": (0.0, 0.9),
    "SPM_t0": (-20.0, 20.0), "SPM_tau_fall": (5.0, 93.0), "SPM_tau_rise": (1.0, 45.0),
    "meanra": (0.0, 360.0), "meandec": (-30.0, 90.0), "Amplitude": (0.0, 2.4),
    "AndersonDarling": (0.1, 1.0), "Autocor_length": (1.0, 20.0), "Beyond1Std": (0.05, 0.6),
    "Con": (0.0, 0.13), "Eta_e": (8e-4, 4e0), "ExcessVar": (-5e5, 1.4e-3),
    "GP_DRW_sigma": (1e-4, 1.0), "GP_DRW_tau": (1e-2, 700.0), "Gskew": (-1.0, 1.0),
    "Harmonics_mag": (1e-2, 5.0), "Harmonics_mse": (0.0, 0.0140), "Harmonics_phase": (0.0, 6.28),
    "IAR_phi": (0.0, 1.0), "LinearTrend": (-0.08, 0.08), "MHPS_high": (5e-6, 7.0),
    "MHPS_low": (1e-4, 30.0), "MHPS_ratio": (1e-2, 500.0), "MaxSlope": (1.5e-2, 200.0),
    "Meanvariance": (1.5e-3, 5e-2), "MedianAbsDev": (1e-2, 1.0), "MedianBRP": (0.0, 0.85),
    "Multiband_period": (5e-2, 1e3), "Period_fit": (0.0, 0.25), "delta_period": (3e-8, 5.0),
    "PairSlopeTrend": (-0.3, 0.4), "PercentAmplitude": (0.0, 0.2), "Power_rate": (0.0, 0.9),
    "Psi_CS": (0.0, 0.5), "Psi_eta": (0.05, 3.0), "Pvar": (1e-5, 1.0), "Q31": (0.05, 1.0),
    "Rcs": (0.1, 0.45), "SF_ML_amplitude": (-0.5, 1.7), "SF_ML_gamma": (-0.5, 2.0),
    "Skew": (-1.5, 1.5), "SmallKurtosis": (-1.7, 6.0), "Std": (0.03, 0.6),
    "StetsonK": (0.66, 0.96), "delta_mag": (0.05, 2.0), "dmag_first_det": (-1.0, 6.5),
    "dmag_non_det": (0.0, 6.5), "g-r_max": (-0.5, 2.2), "g-r_mean": (-0.3, 2.2),
    "gal_b": (-67.0, 81.6), "gal_l": (3.2, 356.8), "last_diffmaglim_before": (17.5, 20.9),
    "max_diffmaglim_after": (17.5, 21.0), "max_diffmaglim_before": (19.0, 21.0),
    "median_diffmaglim_after": (17.2, 20.5), "median_diffmaglim_before": (18.4, 20.8),
    "n_non_det_after": (5.0, 100.0), "n_non_det_before": (10.0, 25.0),
    "positive_fraction": (0.0, 1.0), "rb": (0.6, 1.0), "sgscore1": (0.0, 1.0),
    "W1-W2": (-0.5, 1.4), "W2-W3": (-0.3, 4.2), "r-W3": (1.5, 10.0), "r-W2": (0.9, 8.8),
    "g-W3": (1.9, 11.0), "g-W2": (1.0, 10.8),
}
# errores de la tabla original (ver el docstring del módulo)
CORRECCIONES = {"ExcessVar": (-5e-5, 1.4e-3), "SPM_beta": (0.0, 0.9), "SPM_gamma": (1.0, 65.0)}
ESCALAS = {**ESCALAS_REPOSITORIO, **CORRECCIONES}
USAR_LOG = (
    "Eta_e", "GP_DRW_sigma", "GP_DRW_tau", "Harmonics_mag", "MHPS_high", "MaxSlope",
    "Meanvariance", "MedianAbsDev", "Multiband_period", "Pvar",
)
USAR_RECORTE_Y_LOG = ("MHPS_low", "MHPS_ratio", "delta_period")
# nuestras features que en el repositorio tienen otro nombre o no están en su tabla
ALIAS = {"PPE": "Period_fit", "Period_band": "Multiband_period"}

# banned_features de src/utils/normalize.py, con _1 -> _g y _2 -> _r
FEATURES_PROHIBIDAS = (
    "mean_mag_g", "mean_mag_r", "min_mag_g", "min_mag_r", "Mean_g", "Mean_r",
    "n_det_g", "n_det_r", "n_pos_g", "n_pos_r", "n_neg_g", "n_neg_r",
    "first_mag_g", "first_mag_r", "MHPS_non_zero_g", "MHPS_non_zero_r",
    "MHPS_PN_flag_g", "MHPS_PN_flag_r", "W1", "W2", "W3", "W4", "iqr_g", "iqr_r",
    "delta_mjd_fid_g", "delta_mjd_fid_r", "last_mjd_before_fid_g", "last_mjd_before_fid_r",
    "g-r_ml", "MHAOV_Period_g", "MHAOV_Period_r",
)
VALOR_NAN = -1.1


def clave_escala(columna: str) -> str | None:
    """Clave de ESCALAS para una feature: la más larga contenida en su nombre (o la de su alias).
    None si no tiene rango en la tabla del repositorio."""
    for prefijo, clave in ALIAS.items():
        if columna.startswith(prefijo + "_"):
            return clave
    candidatas = [k for k in ESCALAS if k in columna]
    return max(candidatas, key=len) if candidatas else None


def _a_log(v: np.ndarray) -> np.ndarray:
    """log(v) para v > 0, -inf para v <= 0 y NaN donde v es NaN."""
    positivo = v > 0
    salida = np.where(positivo, np.log(np.where(positivo, v, 1.0)), -np.inf)
    return np.where(np.isnan(v), np.nan, salida)


def normalizar_columna(v: np.ndarray, minimo: float, maximo: float, modo: str) -> np.ndarray:
    """tanh((t(v) - t(mín)) / (t(máx) - t(mín)) - 0.5) con t = identidad, log o recorte + log.
    Deja los NaN como NaN."""
    v = np.asarray(v, dtype=float)
    if modo == "log":
        v, minimo, maximo = _a_log(v), np.log(minimo), np.log(maximo)
    elif modo == "recorte_y_log":
        v = np.log(np.clip(v, minimo, None))
        minimo, maximo = np.log(minimo), np.log(maximo)
    elif modo != "lineal":
        raise ValueError(f"modo desconocido: {modo}")
    return np.tanh((v - minimo) / (maximo - minimo) - 0.5)


def _modo(clave: str | None) -> str:
    if clave in USAR_LOG:
        return "log"
    if clave in USAR_RECORTE_Y_LOG:
        return "recorte_y_log"
    return "lineal"


def _rango_de_train(s: pd.Series, modo: str) -> tuple[float, float]:
    """Percentiles 1 y 99 de train (de los valores positivos si después va un log)."""
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    if modo != "lineal":
        s = s[s > 0]
    if len(s) == 0:
        return (1e-3, 1.0) if modo != "lineal" else (0.0, 1.0)
    minimo, maximo = float(s.quantile(0.01)), float(s.quantile(0.99))
    if maximo <= minimo:
        maximo = minimo * 10 if (modo != "lineal" and minimo > 0) else minimo + 1.0
    return minimo, maximo


@dataclass
class PreprocesadorALeRCE:
    """Normalización del repositorio (rangos fijos, log, tanh) con los NaN en -1.1.

    `rangos="repositorio"`: los rangos fijos de su tabla (con CORRECCIONES). `rangos="train"`: la
    misma fórmula con rangos sacados de train (percentiles 1 y 99).
    `nan="mediana"` imputa en cambio la mediana de train (ya normalizada), para separar el efecto
    de la escala del efecto de marcar los faltantes con un valor propio.
    Lo que se ajusta con train: los rangos (todos con "train"; con "repositorio" solo los de las
    features sin rango en la tabla) y, con `nan="mediana"`, las medianas.
    """

    nan: str = "constante"
    rangos: str = "repositorio"
    columnas_: list[str] = field(default_factory=list)
    rangos_: dict[str, tuple[float, float, str]] = field(default_factory=dict, repr=False)
    mediana_: pd.Series | None = field(default=None, repr=False)

    def ajustar(self, x_train: pd.DataFrame) -> PreprocesadorALeRCE:
        if self.nan not in ("constante", "mediana"):
            raise ValueError("nan debe ser 'constante' o 'mediana'")
        if self.rangos not in ("repositorio", "train"):
            raise ValueError("rangos debe ser 'repositorio' o 'train'")
        self.columnas_ = list(x_train.columns)
        self.rangos_ = {}
        for c in self.columnas_:
            clave = clave_escala(c)
            modo = _modo(clave)
            if clave is None or self.rangos == "train":
                minimo, maximo = _rango_de_train(x_train[c], modo)
            else:
                minimo, maximo = ESCALAS[clave]
            self.rangos_[c] = (minimo, maximo, modo)
        if self.nan == "mediana":
            self.mediana_ = self._normalizar(x_train).median()
        return self

    def _normalizar(self, x: pd.DataFrame) -> pd.DataFrame:
        x = x[self.columnas_].replace([np.inf, -np.inf], np.nan)
        salida = {
            c: normalizar_columna(x[c].to_numpy(dtype=float), *self.rangos_[c])
            for c in self.columnas_
        }
        return pd.DataFrame(salida, index=x.index)

    def transformar(self, x: pd.DataFrame) -> pd.DataFrame:
        if not self.rangos_:
            raise RuntimeError("El preprocesador no está ajustado")
        normalizado = self._normalizar(x)
        if self.nan == "mediana":
            return normalizado.fillna(self.mediana_).fillna(0.0)
        return normalizado.fillna(VALOR_NAN)


def sin_prohibidas(columnas: Sequence[str]) -> list[str]:
    """Las columnas que no están en FEATURES_PROHIBIDAS."""
    return [c for c in columnas if c not in FEATURES_PROHIBIDAS]


def columnas_repositorio(columnas: Sequence[str]) -> list[str]:
    """Features que usa el repositorio: todas menos las prohibidas (y oid).

    A diferencia del preprocesamiento "actual", no se descartan las no-detecciones ni los colores
    WISE: tienen rango en la tabla del repositorio y sus faltantes quedan en -1.1."""
    return [c for c in sin_prohibidas(columnas) if c != "oid"]


def pasa_detecciones(x_crudo: pd.DataFrame) -> np.ndarray:
    """Al menos 6 detecciones en g y en r (preprocessing/main.py del repositorio). Es lo mismo que
    protocolo.filtro_detecciones, sin importar torch."""
    return ((x_crudo["n_det_g"].fillna(0) >= 6) & (x_crudo["n_det_r"].fillna(0) >= 6)).to_numpy()


def filtro_calidad(
    x_crudo: pd.DataFrame, oids: pd.Series, lcs: pd.DataFrame | None = None
) -> np.ndarray:
    """Objetos que pasan el filtro del repositorio: >= 6 detecciones en g y en r y, si se pasan
    las detecciones (`lcs` con oid, fid, corrected y dubious), magnitudes corregidas y ninguna
    detección dudosa en cada banda."""
    from ic_project.protocolo import filtro_detecciones, filtro_flags

    pasa = filtro_detecciones(x_crudo)
    if lcs is not None:
        pasa = pasa & filtro_flags(oids, lcs)
    return pasa


def pesos_balanceados(y: np.ndarray) -> np.ndarray:
    """Peso de muestreo de cada objeto: 1 / (número de objetos de su clase), como weighted_sampler
    del repositorio. Con estos pesos cada clase aparece en promedio lo mismo en cada lote."""
    y = np.asarray(y)
    _, inversa, conteos = np.unique(y, return_inverse=True, return_counts=True)
    return 1.0 / conteos[inversa]
