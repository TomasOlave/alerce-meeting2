"""Preprocesamiento de AnomalyALeRCE adaptado a nuestros datos."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ic_project.modelos import _loader
from ic_project.preprocesamiento_alerce import (
    ESCALAS,
    ESCALAS_REPOSITORIO,
    VALOR_NAN,
    PreprocesadorALeRCE,
    clave_escala,
    normalizar_columna,
    pesos_balanceados,
    sin_prohibidas,
)


def test_clave_mas_especifica_y_alias() -> None:
    # el repositorio se queda con la primera clave contenida: PercentAmplitude -> Amplitude
    assert clave_escala("PercentAmplitude_g") == "PercentAmplitude"
    assert clave_escala("Amplitude_r") == "Amplitude"
    assert clave_escala("Beyond1Std_g") == "Beyond1Std"
    assert clave_escala("PPE_g_r") == "Period_fit"
    assert clave_escala("Period_band_r") == "Multiband_period"
    assert clave_escala("n_det_g") is None


def test_correcciones_de_la_tabla() -> None:
    assert ESCALAS_REPOSITORIO["ExcessVar"][0] == -5e5
    assert ESCALAS["ExcessVar"] == (-5e-5, 1.4e-3)
    assert ESCALAS["SPM_beta"] == (0.0, 0.9)
    assert ESCALAS["SPM_gamma"] == (1.0, 65.0)


def test_formula_lineal() -> None:
    v = normalizar_columna(np.array([2.0, 4.0, 6.0, np.nan]), 2.0, 6.0, "lineal")
    assert np.allclose(v[:3], np.tanh([-0.5, 0.0, 0.5]))
    assert np.isnan(v[3])


def test_log_y_valores_no_positivos() -> None:
    # en escala log el centro del rango [0.01, 100] es 1; los valores <= 0 quedan en -1
    v = normalizar_columna(np.array([1.0, 0.01, 0.0, -3.0, np.nan]), 0.01, 100.0, "log")
    assert np.isclose(v[0], 0.0)
    assert np.isclose(v[1], np.tanh(-0.5))
    assert v[2] == -1.0 and v[3] == -1.0
    assert np.isnan(v[4])


def test_recorte_y_log() -> None:
    v = normalizar_columna(np.array([1e-9, 1e-4]), 1e-4, 30.0, "recorte_y_log")
    assert np.allclose(v, np.tanh(-0.5))


def _frame(n: int = 200, semilla: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    return pd.DataFrame({
        "Amplitude_g": rng.uniform(0, 2.4, n),
        "Eta_e_g": rng.uniform(0.001, 4, n),
        "n_det_g": rng.integers(10, 110, n).astype(float),  # sin rango en la tabla
    })


def test_nan_constante_y_rango_de_train_para_features_sin_tabla() -> None:
    train = _frame()
    prep = PreprocesadorALeRCE().ajustar(train)
    minimo, maximo, modo = prep.rangos_["n_det_g"]
    assert modo == "lineal"
    assert np.isclose(minimo, train["n_det_g"].quantile(0.01))
    assert np.isclose(maximo, train["n_det_g"].quantile(0.99))
    assert prep.rangos_["Amplitude_g"] == (0.0, 2.4, "lineal")
    assert prep.rangos_["Eta_e_g"][2] == "log"

    nuevo = pd.DataFrame(
        {"Amplitude_g": [np.nan, 1.2], "Eta_e_g": [0.5, 0.5], "n_det_g": [1e6, 50]}
    )
    out = prep.transformar(nuevo)
    assert out.loc[0, "Amplitude_g"] == VALOR_NAN
    assert np.isclose(out.loc[1, "Amplitude_g"], 0.0)
    assert 0.99 < out.loc[0, "n_det_g"] <= 1.0  # fuera del rango: tanh lo comprime, no explota
    assert out.abs().max().max() <= 1.1


def test_nan_mediana_y_rangos_de_train() -> None:
    train = _frame()
    prep = PreprocesadorALeRCE(nan="mediana", rangos="train").ajustar(train)
    minimo, maximo, _ = prep.rangos_["Amplitude_g"]
    assert np.isclose(minimo, train["Amplitude_g"].quantile(0.01))
    assert np.isclose(maximo, train["Amplitude_g"].quantile(0.99))
    faltante = pd.DataFrame({"Amplitude_g": [np.nan], "Eta_e_g": [1.0], "n_det_g": [50]})
    out = prep.transformar(faltante)
    assert np.isclose(out.loc[0, "Amplitude_g"], prep.mediana_["Amplitude_g"])
    # transformar no vuelve a ajustar: el mismo valor da lo mismo con o sin otros objetos
    a = prep.transformar(pd.DataFrame({"Amplitude_g": [1.0], "Eta_e_g": [1.0], "n_det_g": [50]}))
    b = prep.transformar(
        pd.DataFrame({"Amplitude_g": [1.0, 100.0], "Eta_e_g": [1.0, 9.0], "n_det_g": [50, 1e5]})
    )
    assert np.allclose(a.iloc[0], b.iloc[0])


def test_sin_prohibidas() -> None:
    assert sin_prohibidas(["n_det_g", "Amplitude_g", "mean_mag_r", "iqr_g", "Period_band_g"]) == [
        "Amplitude_g",
        "Period_band_g",
    ]


def test_lotes_balanceados() -> None:
    y = np.array([0] * 900 + [1] * 100)
    pesos = pesos_balanceados(y)
    assert np.isclose(pesos[y == 0].sum(), pesos[y == 1].sum())
    x = np.zeros((1000, 2), dtype=np.float32)
    x[y == 1] = 1.0
    import torch

    torch.manual_seed(0)
    loader = _loader(x, None, batch=100, shuffle=True, clases_balanceo=y)
    vistos = np.concatenate([xb[:, 0].numpy() for (xb,) in loader])
    assert len(vistos) == 1000
    assert 0.4 < vistos.mean() < 0.6  # sin balancear, la clase 1 sería el 10%
