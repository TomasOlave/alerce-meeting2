"""El pipeline con el preprocesamiento del repositorio del paper (PREPROCESAMIENTO = "alerce").

No importa torch: se puede correr sin PyTorch instalado.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ic_project.preprocesamiento import preparar_conjuntos
from ic_project.preprocesamiento_alerce import (
    FEATURES_PROHIBIDAS,
    VALOR_NAN,
    columnas_repositorio,
    pasa_detecciones,
)


def _datos(n: int = 400, semilla: int = 0) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    rng = np.random.default_rng(semilla)
    clases = np.array(["CEP", "DSCT", "EB", "LPV", "RRL"])
    y = pd.Series(clases[np.arange(n) % 5])
    x = pd.DataFrame(
        {
            "Multiband_period_g_r": rng.uniform(0.05, 500, n),
            "Amplitude_g": rng.uniform(0, 2, n),
            "dmag_non_det_fid_g": np.where(rng.random(n) < 0.4, np.nan, rng.uniform(0, 6, n)),
            "r-W2": rng.uniform(1, 8, n),
            "n_det_g": rng.integers(0, 50, n),
            "n_det_r": rng.integers(0, 50, n),
            "mean_mag_g": rng.uniform(14, 20, n),
        }
    )
    oids = pd.Series([f"ZTF{i:05d}" for i in range(n)])
    return x, y, oids


def test_columnas_del_repositorio_sacan_solo_las_prohibidas() -> None:
    x, _, _ = _datos()
    columnas = columnas_repositorio(list(x.columns) + ["oid"])
    assert "oid" not in columnas
    assert not set(columnas) & set(FEATURES_PROHIBIDAS)
    # a diferencia del preprocesamiento actual, quedan las no-detecciones y los colores WISE
    assert {"dmag_non_det_fid_g", "r-W2"} <= set(columnas)


def test_preparar_conjuntos_con_el_preprocesamiento_del_repositorio() -> None:
    x, y, oids = _datos()
    c, _, descartadas = preparar_conjuntos(x, y, oids, solo_periodo_color=False, metodo="alerce")
    pasa = pasa_detecciones(x)
    total = sum(len(c[f"y_{s}"]) for s in ("train", "val", "test"))
    assert total == pasa.sum()  # el filtro de >= 6 detecciones se aplica antes de partir
    assert set(c["oid_train"]).isdisjoint(c["oid_test"])
    assert set(c["oid_train"]).isdisjoint(c["oid_val"])
    assert c["x_train"].shape[1] == 4  # 7 columnas menos 3 prohibidas
    assert {"n_det_g", "n_det_r", "mean_mag_g"} <= set(descartadas)
    for s in ("train", "val", "test"):
        v = c[f"x_{s}"]
        assert np.isfinite(v).all()
        # tanh deja todo en (-1, 1); los faltantes quedan en -1.1
        assert ((np.abs(v) < 1) | np.isclose(v, VALOR_NAN)).all()
    assert np.isclose(c["x_train"], VALOR_NAN).any()


def test_metodo_actual_sigue_disponible() -> None:
    x, y, oids = _datos()
    c, _, _ = preparar_conjuntos(x, y, oids, solo_periodo_color=False, excluir=(), metodo="actual")
    assert sum(len(c[f"y_{s}"]) for s in ("train", "val", "test")) == len(y)  # sin filtro
