"""Búsqueda de candidatos a anomalía en todas las estrellas, con validación cruzada.

Pérez-Carrasco et al. (2023, sección 5) entrenan con estrellas etiquetadas y buscan candidatos en
500 mil curvas de luz que el modelo nunca vio; de cada clase eligen las 10 con mayor puntaje, que
inspecciona a ojo un equipo de astrónomos. Aquí no hay estrellas sin etiqueta: las 8419 son el
conjunto etiquetado. Para buscar en todas sin puntuar una estrella con un modelo que la vio
(MCDSVDD acerca las de train a su centro, así que se verían normales), se usa validación cruzada:

1. Las estrellas se dividen en `n_folds` partes estratificadas por clase.
2. Para cada parte, los modelos se entrenan con las otras (un 15% de ellas queda de validación
   para el early stopping y el umbral) y puntúan la parte que quedó fuera.
3. Así cada estrella recibe un puntaje de un modelo que no la vio, como el test del notebook.

Detectores (los del detector final, FEATURES_GMM_DAGMM en config.py):
- MCDSVDD con 140 features: puntaje = distancia al centro más cercano / umbral de ese centro
  (percentil PERCENTIL_ANOMALIA de validación). Se entrena con varias `semillas_mcdsvdd`; la
  columna `mcd_semillas` cuenta en cuántas queda sobre el umbral (estabilidad).
- GMM (sobre el latente de un autoencoder) y DAGMM con 30 features: puntaje = -log p(z) y
  energía. `*_exceso` = puntaje - umbral de validación (en nats: cuántas veces menos densidad
  que el umbral, en escala log), comparable entre folds.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.signal import lombscargle
from sklearn.model_selection import StratifiedKFold, train_test_split

from ic_project.anomalias import detectar, distancias, umbrales_por_centro
from ic_project.config import (
    EPOCAS_AE,
    FEATURES_EXCLUIDAS,
    FEATURES_GMM_DAGMM,
    N_COMPONENTES_GMM,
    PERCENTIL_ANOMALIA,
    SEMILLA,
    Z_DIM,
)
from ic_project.dagmm import entrenar_dagmm, salidas_dagmm
from ic_project.gmm import MezclaGaussianas
from ic_project.modelos import entrenar_autoencoder, entrenar_mcdsvdd, latente
from ic_project.protocolo import preparar_fold

SEMILLAS_MCDSVDD = (42, 0, 1, 2, 3)


def _clase_por_grupo(grupo_train: np.ndarray, y_train: np.ndarray, grupo: np.ndarray) -> np.ndarray:
    """Clase más común de las estrellas de train de cada grupo (para "otra clase")."""
    mayoritaria = pd.Series(y_train).groupby(grupo_train).agg(lambda s: s.mode()[0])
    return mayoritaria.reindex(grupo).to_numpy()


def _percentil(s_val: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Fracción de validación con puntaje menor o igual (0.99 = en el 1% más anómalo)."""
    return np.searchsorted(np.sort(s_val), s, side="right") / len(s_val)


def puntuar_validacion_cruzada(
    x_crudo: pd.DataFrame,
    y: np.ndarray,
    n_folds: int = 5,
    semillas_mcdsvdd: Sequence[int] = SEMILLAS_MCDSVDD,
    columnas_gmm: Sequence[str] = FEATURES_GMM_DAGMM,
    excluir: tuple[str, ...] = FEATURES_EXCLUIDAS,
    proporcion_val: float = 0.15,
    percentil: float = PERCENTIL_ANOMALIA,
    z_dim: int = Z_DIM,
    epocas_ae: int = EPOCAS_AE,
    epocas_dagmm: int = 200,
    semilla: int = SEMILLA,
    verbose: bool = True,
    **kw_mcdsvdd,
) -> pd.DataFrame:
    """Una fila por estrella (en el orden de `x_crudo`) con el puntaje de cada detector, calculado
    por un modelo que no la vio. Ver el docstring del módulo."""
    y = np.asarray(y)
    x_crudo = x_crudo.reset_index(drop=True)
    clases = sorted(set(y))
    mapa = {c: i for i, c in enumerate(clases)}
    filas = []
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=semilla)
    for fold, (idx_resto, idx_fuera) in enumerate(skf.split(np.zeros(len(y)), y)):
        t0 = time.perf_counter()
        idx_tr, idx_va = train_test_split(
            idx_resto, test_size=proporcion_val, stratify=y[idx_resto], random_state=semilla
        )
        otros = {"val": idx_va, "fuera": idx_fuera}
        datos = preparar_fold(x_crudo, idx_tr, otros, excluir, metodo="actual")
        datos_30 = preparar_fold(x_crudo, idx_tr, otros, columnas=tuple(columnas_gmm))
        y_tr = np.array([mapa[c] for c in y[idx_tr]])
        y_va = np.array([mapa[c] for c in y[idx_va]])
        fila = pd.DataFrame({"indice": idx_fuera, "clase": y[idx_fuera], "fold": fold})

        # MCDSVDD (140 features), una vez por semilla
        razones, anomalias = [], []
        for s in semillas_mcdsvdd:
            ae, _ = entrenar_autoencoder(
                datos["train"], datos["val"], z_dim=z_dim, n_epocas=epocas_ae, semilla=s
            )
            mcd, _ = entrenar_mcdsvdd(
                datos["train"], y_tr, datos["val"], y_va, autoencoder=ae, z_dim=z_dim,
                semilla=s, **kw_mcdsvdd,
            )
            umbrales = umbrales_por_centro(distancias(mcd, datos["val"]), percentil)
            det = detectar(distancias(mcd, datos["fuera"]), umbrales)
            if s == semillas_mcdsvdd[0]:
                fila["mcd_centro"] = np.asarray(clases)[det["centro"].to_numpy()]
                fila["mcd_razon"] = det["razon_umbral"].to_numpy()
                fila["mcd_anomalia"] = det["anomalia"].to_numpy()
            razones.append(det["razon_umbral"].to_numpy())
            anomalias.append(det["anomalia"].to_numpy())
        fila["mcd_razon_media"] = np.mean(razones, axis=0)
        fila["mcd_semillas"] = np.sum(anomalias, axis=0)

        # GMM sobre el latente de un autoencoder con las 30 features
        ae_30, _ = entrenar_autoencoder(
            datos_30["train"], datos_30["val"], z_dim=z_dim, n_epocas=epocas_ae, semilla=semilla
        )
        z_tr, z_va, z_fu = (latente(ae_30, datos_30[k]) for k in ("train", "val", "fuera"))
        gmm = MezclaGaussianas(N_COMPONENTES_GMM, n_init=5, random_state=semilla).fit(z_tr)
        s_va, s_fu = -gmm.score_samples(z_va), -gmm.score_samples(z_fu)
        umbral = np.percentile(s_va, percentil)
        fila["gmm_puntaje"] = s_fu
        fila["gmm_exceso"] = s_fu - umbral
        fila["gmm_percentil"] = _percentil(s_va, s_fu)
        fila["gmm_anomalia"] = s_fu > umbral
        fila["gmm_componente"] = gmm.predict(z_fu)
        fila["gmm_clase_componente"] = _clase_por_grupo(
            gmm.predict(z_tr), y[idx_tr], fila["gmm_componente"].to_numpy()
        )

        # DAGMM con las 30 features
        dagmm, _ = entrenar_dagmm(
            datos_30["train"], datos_30["val"], n_componentes=N_COMPONENTES_GMM, z_dim=z_dim,
            n_epocas=epocas_dagmm, semilla=semilla,
        )
        e_va = salidas_dagmm(dagmm, datos_30["val"])["energia"]
        salida = salidas_dagmm(dagmm, datos_30["fuera"])
        umbral = np.percentile(e_va, percentil)
        fila["dagmm_energia"] = salida["energia"]
        fila["dagmm_exceso"] = salida["energia"] - umbral
        fila["dagmm_percentil"] = _percentil(e_va, salida["energia"])
        fila["dagmm_anomalia"] = salida["energia"] > umbral
        grupo_tr = salidas_dagmm(dagmm, datos_30["train"])["gamma"].argmax(axis=1)
        fila["dagmm_clase_componente"] = _clase_por_grupo(
            grupo_tr, y[idx_tr], salida["gamma"].argmax(axis=1)
        )

        filas.append(fila)
        if verbose:
            print(
                f"fold {fold}: {len(idx_fuera)} estrellas | anomalias MCDSVDD "
                f"{int(fila['mcd_anomalia'].sum())}, GMM {int(fila['gmm_anomalia'].sum())}, "
                f"DAGMM {int(fila['dagmm_anomalia'].sum())} | {time.perf_counter() - t0:.0f}s",
                flush=True,
            )
    return pd.concat(filas).sort_values("indice").reset_index(drop=True)


def top_por_clase(
    puntajes: pd.DataFrame, columna: str, n: int = 10, clase: str = "clase"
) -> pd.DataFrame:
    """Las `n` estrellas con mayor `columna` de cada clase (Pérez-Carrasco et al. 2023 eligen 10
    por clase para que los candidatos no se concentren en pocas clases). Agrega el puesto dentro
    de la clase."""
    orden = puntajes.sort_values(columna, ascending=False)
    top = orden.groupby(clase, sort=True).head(n).copy()
    top["puesto"] = top.groupby(clase).cumcount() + 1
    return top.sort_values([clase, "puesto"])


def periodo_lomb_scargle(
    mjd: np.ndarray,
    mag: np.ndarray,
    periodo_min: float = 0.05,
    periodo_max: float = 1000.0,
    sobremuestreo: int = 2,
    n_max: int = 80_000,
    n_picos: int = 10,
    bloque: int = 4096,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Período (días) del pico más alto del periodograma de Lomb-Scargle, y el periodograma
    grueso (frecuencias en ciclos por día, potencia normalizada).

    Dos etapas, para que sea rápido: una grilla lineal en frecuencia con paso
    1 / (sobremuestreo * duración de la curva) (a lo más `n_max` frecuencias) ubica los picos, y
    después se refina alrededor de los `n_picos` más altos con una grilla 50 veces más fina. Se
    calcula por bloques: scipy arma una matriz detecciones x frecuencias, que con miles de
    detecciones y cientos de miles de frecuencias no cabe en memoria."""
    mjd = np.asarray(mjd, dtype=float)
    mag = np.asarray(mag, dtype=float)
    duracion = float(np.ptp(mjd)) if len(mjd) > 1 else 0.0
    if len(mjd) < 5 or duracion <= 0:
        return float("nan"), np.array([]), np.array([])
    centrada = mag - mag.mean()

    def potencia_en(frec: np.ndarray) -> np.ndarray:
        return np.concatenate([
            lombscargle(mjd, centrada, 2 * np.pi * frec[i : i + bloque], normalize=True)
            for i in range(0, len(frec), bloque)
        ])

    f_min, f_max = 1 / periodo_max, 1 / periodo_min
    n = int(min(n_max, max(1000, (f_max - f_min) * sobremuestreo * duracion)))
    frecuencias = np.linspace(f_min, f_max, n)
    potencia = potencia_en(frecuencias)
    paso = frecuencias[1] - frecuencias[0]
    mejor_f, mejor_p = frecuencias[np.argmax(potencia)], potencia.max()
    for j in np.argsort(potencia)[::-1][:n_picos]:
        desde, hasta = max(f_min, frecuencias[j] - paso), min(f_max, frecuencias[j] + paso)
        fina = np.linspace(desde, hasta, 101)
        pot_fina = potencia_en(fina)
        if pot_fina.max() > mejor_p:
            mejor_f, mejor_p = fina[np.argmax(pot_fina)], pot_fina.max()
    return float(1 / mejor_f), frecuencias, potencia


def comparar_periodos(p_lomb_scargle: float, p_catalogo: float, tolerancia: float = 0.02) -> str:
    """Relación entre el período recalculado y el del catálogo: "igual", "mitad" (Lomb-Scargle
    da P/2, lo normal en binarias eclipsantes), "doble" u "otro"."""
    if not (np.isfinite(p_lomb_scargle) and np.isfinite(p_catalogo)) or p_catalogo <= 0:
        return "sin dato"
    razon = p_lomb_scargle / p_catalogo
    for nombre, valor in (("igual", 1.0), ("mitad", 0.5), ("doble", 2.0)):
        if abs(razon / valor - 1) < tolerancia:
            return nombre
    return "otro"
