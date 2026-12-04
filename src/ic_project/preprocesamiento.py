"""Partición y transformaciones ajustadas solo con el conjunto de entrenamiento."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ic_project.config import (
    COLUMNAS_ARCSINH,
    COLUMNAS_MODELO,
    COLUMNAS_PERIODO,
    FEATURES_EXCLUIDAS,
    PREPROCESAMIENTO,
    PROPORCION_TEST,
    PROPORCION_VAL,
    SEMILLA,
)
from ic_project.preprocesamiento_alerce import (
    PreprocesadorALeRCE,
    columnas_repositorio,
    pasa_detecciones,
)


def columnas_a_descartar(columnas: pd.Index) -> list[str]:
    """No-detecciones previas a la primera alerta y colores WISE (NaN no físicos)."""
    bloque_before = [
        c
        for c in columnas
        if ("_before_fid_" in c) or ("dmag_non_det_" in c) or ("dmag_first_det_" in c)
    ]
    bloque_wise = [c for c in columnas if ("W1" in c or "W2" in c or "W3" in c)]
    return sorted(set(bloque_before) | set(bloque_wise))


def columnas_del_modelo(columnas: pd.Index) -> list[str]:
    """Periodo y color g-r, en un orden fijo. Si falta alguna, se omite."""
    return [c for c in COLUMNAS_MODELO if c in columnas]


def limites_recorte(train: pd.DataFrame, recorte: tuple) -> tuple[pd.Series, pd.Series]:
    """Límites inferior y superior de cada feature para recortar valores extremos (solo train).

    ("ninguno",) | ("percentil", p): percentiles p y 100 - p | ("tukey", k): Q1 - k IQR y
    Q3 + k IQR. Con Tukey, las features con IQR = 0 no se recortan (quedarían en un solo valor).
    """
    if recorte[0] == "ninguno":
        infinito = pd.Series(np.inf, index=train.columns)
        return -infinito, infinito
    if recorte[0] == "percentil":
        p = recorte[1] / 100
        return train.quantile(p), train.quantile(1 - p)
    if recorte[0] == "tukey":
        q1, q3 = train.quantile(0.25), train.quantile(0.75)
        iqr = q3 - q1
        inf, sup = q1 - recorte[1] * iqr, q3 + recorte[1] * iqr
        return inf.where(iqr > 0, -np.inf), sup.where(iqr > 0, np.inf)
    raise ValueError(f"recorte desconocido: {recorte}")


def features_a_quitar(
    pct_nan: pd.Series, importancia: pd.Series, objetivo: int, umbral_nan: float = 8.5
) -> list[str]:
    """Features a quitar para quedar con `objetivo` (de las que no se descartan).

    Primero salen las que tienen NaN >= umbral_nan (%) y están en la mitad menos importante;
    después, las de menor importancia. `pct_nan` e `importancia` (por ejemplo, de un random
    forest) tienen que calcularse solo con train y tener el mismo índice.
    """
    n_quitar = len(importancia) - objetivo
    if n_quitar <= 0:
        return []
    de_menos_a_mas = list(importancia.sort_values(kind="stable").index)
    puesto = importancia.rank(ascending=False)
    primero = [
        c for c in de_menos_a_mas if pct_nan[c] >= umbral_nan and puesto[c] > len(importancia) / 2
    ]
    quitar = primero[:n_quitar]
    quitar += [c for c in de_menos_a_mas if c not in quitar][: n_quitar - len(quitar)]
    return quitar


def _columnas_log(frame: pd.DataFrame) -> list[str]:
    candidatas = [
        c
        for c in frame.columns
        if c.startswith("Harmonics_mag_")
        or c.startswith("GP_DRW_")
        or c.startswith("MHPS_low")
        or c.startswith("MHPS_high")
    ]
    validas = []
    for c in candidatas:
        s = frame[c].dropna()
        if len(s) == 0 or (s >= 0).all():
            validas.append(c)
    return validas


def especificar_transformaciones(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Elige columnas a transformar usando solo el frame entregado (el de train)."""
    return {
        "log": _columnas_log(frame),
        "periodo": [c for c in COLUMNAS_PERIODO if c in frame.columns],
        "arcsinh": [c for c in COLUMNAS_ARCSINH if c in frame.columns],
    }


def aplicar_transformaciones_elemento(
    frame: pd.DataFrame, spec: dict[str, list[str]] | None = None
) -> pd.DataFrame:
    """log1p / log10 / arcsinh. Si `spec` viene de train, val y test usan las mismas columnas."""
    out = frame.copy()
    if spec is None:
        spec = especificar_transformaciones(out)
    cols_log = [c for c in spec["log"] if c in out.columns]
    if cols_log:
        out[cols_log] = np.log1p(out[cols_log].clip(lower=0))
    for c in spec["periodo"]:
        if c in out.columns:
            out[c] = np.log10(out[c].clip(lower=1e-8))
    cols_a = [c for c in spec["arcsinh"] if c in out.columns]
    if cols_a:
        out[cols_a] = np.arcsinh(out[cols_a])
    return out


@dataclass
class Preprocesador:
    """Winsorización, imputación mediana y z-score, todos aprendidos en train.

    La escala es la desviación estándar y no el IQR: con IQR las features de cola
    pesada (Harmonics_mag_*, delta_period_*) quedaban con valores de cientos y se
    llevaban casi todo el MSE del autoencoder.
    """

    cuantiles_inf_: pd.Series = field(default=None, repr=False)
    cuantiles_sup_: pd.Series = field(default=None, repr=False)
    mediana_: pd.Series = field(default=None, repr=False)
    media_: pd.Series = field(default=None, repr=False)
    escala_: pd.Series = field(default=None, repr=False)
    columnas_: list[str] = field(default_factory=list)

    def ajustar(self, x_train: pd.DataFrame) -> Preprocesador:
        self.columnas_ = list(x_train.columns)
        self.cuantiles_inf_ = x_train.quantile(0.01)
        self.cuantiles_sup_ = x_train.quantile(0.99)
        recortado = self._recortar(x_train)
        self.mediana_ = recortado.median()
        imputado = recortado.fillna(self.mediana_)
        self.media_ = imputado.mean()
        # una columna constante queda en 0 en vez de dividir por 0
        self.escala_ = imputado.std(ddof=0).replace(0, 1.0)
        return self

    def _recortar(self, x: pd.DataFrame) -> pd.DataFrame:
        return x.clip(lower=self.cuantiles_inf_, upper=self.cuantiles_sup_, axis=1)

    def transformar(self, x: pd.DataFrame) -> pd.DataFrame:
        if self.mediana_ is None:
            raise RuntimeError("El preprocesador no está ajustado")
        x = x[self.columnas_]
        recortado = self._recortar(x)
        imputado = recortado.fillna(self.mediana_)
        return (imputado - self.media_) / self.escala_


def particionar(
    x: pd.DataFrame,
    y: pd.Series,
    oids: pd.Series,
    semilla: int = SEMILLA,
    test: float = PROPORCION_TEST,
    val: float = PROPORCION_VAL,
) -> dict[str, pd.DataFrame | pd.Series]:
    """Train / val / test estratificado. Ningún objeto se comparte entre conjuntos."""
    x_tv, x_test, y_tv, y_test, oid_tv, oid_test = train_test_split(
        x, y, oids, test_size=test, random_state=semilla, stratify=y
    )
    val_relativo = val / (1.0 - test)
    x_train, x_val, y_train, y_val, oid_train, oid_val = train_test_split(
        x_tv, y_tv, oid_tv, test_size=val_relativo, random_state=semilla, stratify=y_tv
    )
    return {
        "x_train": x_train.reset_index(drop=True),
        "x_val": x_val.reset_index(drop=True),
        "x_test": x_test.reset_index(drop=True),
        "y_train": y_train.reset_index(drop=True),
        "y_val": y_val.reset_index(drop=True),
        "y_test": y_test.reset_index(drop=True),
        "oid_train": oid_train.reset_index(drop=True),
        "oid_val": oid_val.reset_index(drop=True),
        "oid_test": oid_test.reset_index(drop=True),
    }


def preparar_conjuntos(
    x: pd.DataFrame,
    y: pd.Series,
    oids: pd.Series,
    semilla: int = SEMILLA,
    solo_periodo_color: bool = True,
    excluir: Sequence[str] = FEATURES_EXCLUIDAS,
    metodo: str | None = None,
    columnas: Sequence[str] | None = None,
) -> tuple[dict[str, np.ndarray | pd.Series], Preprocesador, list[str]]:
    """Descarta columnas problemáticas, se queda con periodo y color, y ajusta solo en train.

    Con `solo_periodo_color=False` entran todas las features que no se descartan, menos las de
    `excluir` (por defecto FEATURES_EXCLUIDAS de config.py; pasar `excluir=()` para usarlas todas).

    `metodo` (por defecto PREPROCESAMIENTO de config.py) solo se usa con `solo_periodo_color=False`:
    "alerce" aplica el preprocesamiento del repositorio del paper (ver `_preparar_alerce`; ahí
    `excluir` no se usa) y "actual" el de esta función.

    `columnas`: si se pasa, entran exactamente esas features (aunque estén entre las que se
    descartan, como los colores WISE) con el preprocesamiento "actual"; `solo_periodo_color`,
    `excluir` y `metodo` no se usan. Ver TOP30_PERIODICO_SANCHEZ_SAEZ en config.py.
    """
    if columnas is not None:
        faltan = [c for c in columnas if c not in x.columns]
        if faltan:
            raise ValueError(f"columnas que no están en los datos: {faltan}")
        malas = [c for c in x.columns if c not in columnas]
        return _preparar_actual(x[list(columnas)], y, oids, semilla, malas)
    metodo = PREPROCESAMIENTO if metodo is None else metodo
    if metodo not in ("alerce", "actual"):
        raise ValueError("metodo debe ser 'alerce' o 'actual'")
    if metodo == "alerce" and not solo_periodo_color:
        return _preparar_alerce(x, y, oids, semilla)
    malas = columnas_a_descartar(x.columns)
    if not solo_periodo_color:
        malas = malas + [c for c in excluir if c in x.columns and c not in malas]
    x_sel = x.drop(columns=malas, errors="ignore")
    descartadas = malas
    if solo_periodo_color:
        quedan = columnas_del_modelo(x_sel.columns)
        if not quedan:
            raise ValueError("No quedaron columnas de periodo o color g-r para el modelo")
        sobran = [c for c in x_sel.columns if c not in quedan]
        descartadas = sorted(set(malas) | set(sobran))
        x_sel = x_sel.loc[:, quedan]
    return _preparar_actual(x_sel, y, oids, semilla, descartadas)


def _preparar_actual(
    x_sel: pd.DataFrame, y: pd.Series, oids: pd.Series, semilla: int, descartadas: list[str]
) -> tuple[dict[str, np.ndarray | pd.Series], Preprocesador, list[str]]:
    """Partición 70/15/15, log/arcsinh, recorte 1-99, mediana y z-score, ajustados con train."""
    partes = particionar(x_sel, y, oids, semilla=semilla)
    spec = especificar_transformaciones(partes["x_train"])
    periodos: dict[str, pd.Series] = {}
    for split in ("train", "val", "test"):
        frame = partes[f"x_{split}"]
        if "Multiband_period_g_r" in frame.columns:
            periodos[split] = frame["Multiband_period_g_r"].copy()
        elif "Period_band_r" in frame.columns:
            periodos[split] = frame["Period_band_r"].copy()
        else:
            periodos[split] = pd.Series(np.nan, index=frame.index)
        partes[f"x_{split}"] = aplicar_transformaciones_elemento(frame, spec)

    prep = Preprocesador().ajustar(partes["x_train"])
    salida: dict[str, np.ndarray | pd.Series] = {}
    for split in ("train", "val", "test"):
        salida[f"x_{split}"] = prep.transformar(partes[f"x_{split}"]).to_numpy(dtype=np.float32)
        salida[f"y_{split}"] = partes[f"y_{split}"]
        salida[f"oid_{split}"] = partes[f"oid_{split}"]
        salida[f"periodo_{split}"] = periodos[split].reset_index(drop=True)
    return salida, prep, descartadas


def _periodo(frame: pd.DataFrame) -> pd.Series:
    for c in ("Multiband_period_g_r", "Period_band_r"):
        if c in frame.columns:
            return frame[c].copy()
    return pd.Series(np.nan, index=frame.index)


def _preparar_alerce(
    x: pd.DataFrame, y: pd.Series, oids: pd.Series, semilla: int
) -> tuple[dict[str, np.ndarray | pd.Series], PreprocesadorALeRCE, list[str]]:
    """Preprocesamiento del repositorio del paper (preprocesamiento_alerce.py):

    1. Filtro de calidad: solo estrellas con >= 6 detecciones en g y en r (antes de partir).
    2. Features: todas menos las prohibidas del repositorio.
    3. Partición 70/15/15 estratificada, igual que el preprocesamiento actual.
    4. Rangos fijos de la tabla del repositorio, log en las que corresponde, tanh y NaN = -1.1.
       Los rangos no se ajustan con los datos, así que no hay fuga entre conjuntos.
    """
    pasa = pasa_detecciones(x)
    x, y, oids = (v[pasa].reset_index(drop=True) for v in (x, y, oids))
    columnas = columnas_repositorio(x.columns)
    descartadas = sorted(set(x.columns) - set(columnas))
    partes = particionar(x[columnas], y, oids, semilla=semilla)
    prep = PreprocesadorALeRCE().ajustar(partes["x_train"])
    salida: dict[str, np.ndarray | pd.Series] = {}
    for split in ("train", "val", "test"):
        frame = partes[f"x_{split}"]
        salida[f"x_{split}"] = prep.transformar(frame).to_numpy(dtype=np.float32)
        salida[f"y_{split}"] = partes[f"y_{split}"]
        salida[f"oid_{split}"] = partes[f"oid_{split}"]
        salida[f"periodo_{split}"] = _periodo(frame).reset_index(drop=True)
    return salida, prep, descartadas
