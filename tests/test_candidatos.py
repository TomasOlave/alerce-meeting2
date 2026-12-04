"""Búsqueda de candidatos: cada estrella se puntúa una vez, con un modelo que no la vio."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ic_project.candidatos import (
    comparar_periodos,
    periodo_lomb_scargle,
    puntuar_validacion_cruzada,
    top_por_clase,
)
from ic_project.datos import tablas_sinteticas, unir_features_etiquetas


def test_cada_estrella_se_puntua_una_vez_y_fuera_de_su_entrenamiento(monkeypatch) -> None:
    import ic_project.candidatos as candidatos

    features, _, oids = tablas_sinteticas(n_por_clase=30, n_obs=4, semilla=2)
    x, _, y = unir_features_etiquetas(features, oids)
    entrenadas = []
    original = candidatos.preparar_fold

    def espia(x_crudo, idx_train, otros, *args, **kw):
        entrenadas.append((set(idx_train), set(otros["val"]), set(otros["fuera"])))
        return original(x_crudo, idx_train, otros, *args, **kw)

    monkeypatch.setattr(candidatos, "preparar_fold", espia)
    puntajes = puntuar_validacion_cruzada(
        x, y.to_numpy(), n_folds=3, semillas_mcdsvdd=(42, 0), z_dim=3, epocas_ae=2,
        epocas_dagmm=2, n_epocas=3, verbose=False,
        columnas_gmm=("Multiband_period_g_r", "Q31_r", "Rcs_r", "r-W2"),
    )
    assert puntajes["indice"].tolist() == list(range(len(y)))
    assert (puntajes["clase"].to_numpy() == y.to_numpy()).all()
    for tr, va, fuera in entrenadas:
        assert fuera.isdisjoint(tr) and fuera.isdisjoint(va) and tr.isdisjoint(va)
    assert puntajes["mcd_semillas"].between(0, 2).all()
    assert (puntajes["mcd_razon"] > 0).all()
    assert puntajes["gmm_percentil"].between(0, 1).all()
    assert (puntajes["gmm_anomalia"] == (puntajes["gmm_exceso"] > 0)).all()


def test_top_por_clase_toma_los_mayores_de_cada_clase() -> None:
    d = pd.DataFrame({"clase": list("AAABBB"), "s": [1.0, 3.0, 2.0, 9.0, 7.0, 8.0]})
    top = top_por_clase(d, "s", n=2)
    assert top["s"].tolist() == [3.0, 2.0, 9.0, 8.0]
    assert top["puesto"].tolist() == [1, 2, 1, 2]


def test_lomb_scargle_encuentra_el_periodo() -> None:
    rng = np.random.default_rng(0)
    mjd = np.sort(rng.uniform(0, 300, 400))
    mag = 15 + 0.4 * np.sin(2 * np.pi * mjd / 0.61) + rng.normal(0, 0.02, len(mjd))
    periodo, frecuencias, potencia = periodo_lomb_scargle(mjd, mag)
    assert abs(periodo - 0.61) < 0.005
    assert len(frecuencias) == len(potencia) > 0
    assert comparar_periodos(periodo, 0.61) == "igual"
    assert comparar_periodos(periodo, 1.22) == "mitad"
    assert comparar_periodos(periodo, 0.305) == "doble"
    assert comparar_periodos(periodo, 3.0) == "otro"
