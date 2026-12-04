"""preparar_conjuntos con una lista de features elegida (p. ej. la Tabla 5 de Sánchez-Sáez et al.).

No importa torch: se puede correr sin PyTorch instalado.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ic_project.config import COLUMNAS_WISE, TOP30_PERIODICO_SANCHEZ_SAEZ
from ic_project.preprocesamiento import preparar_conjuntos


def _datos(n: int = 300, semilla: int = 0) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    rng = np.random.default_rng(semilla)
    clases = np.array(["CEP", "DSCT", "EB", "LPV", "RRL"])
    y = pd.Series(clases[np.arange(n) % 5])
    x = pd.DataFrame(
        {
            "Multiband_period_g_r": rng.uniform(0.05, 500, n),
            "GP_DRW_tau_g": rng.uniform(0, 100, n),
            "Amplitude_g": rng.uniform(0, 2, n),
            "g-W2": np.where(rng.random(n) < 0.2, np.nan, rng.uniform(1, 8, n)),
            "dmag_non_det_fid_g": rng.uniform(0, 6, n),
            "n_det_g": rng.integers(0, 50, n),
        }
    )
    oids = pd.Series([f"ZTF{i:05d}" for i in range(n)])
    return x, y, oids


def test_top30_del_paper() -> None:
    assert len(TOP30_PERIODICO_SANCHEZ_SAEZ) == len(set(TOP30_PERIODICO_SANCHEZ_SAEZ)) == 30
    assert set(COLUMNAS_WISE) <= set(TOP30_PERIODICO_SANCHEZ_SAEZ)
    assert TOP30_PERIODICO_SANCHEZ_SAEZ[0] == "Multiband_period_g_r"  # primera de la Tabla 5


def test_entran_exactamente_las_columnas_elegidas() -> None:
    x, y, oids = _datos()
    elegidas = ["Multiband_period_g_r", "g-W2", "GP_DRW_tau_g"]
    c, prep, descartadas = preparar_conjuntos(x, y, oids, columnas=elegidas)
    # entra el color WISE aunque el preprocesamiento actual lo descarta, y en el orden pedido
    assert prep.columnas_ == elegidas
    assert set(descartadas) == set(x.columns) - set(elegidas)
    assert sum(len(c[f"y_{s}"]) for s in ("train", "val", "test")) == len(y)  # sin filtro
    for s in ("train", "val", "test"):
        assert c[f"x_{s}"].shape[1] == 3
        assert np.isfinite(c[f"x_{s}"]).all()  # los NaN de g-W2 se imputan
    # z-score ajustado en train
    assert np.allclose(c["x_train"].mean(axis=0), 0, atol=1e-5)


def test_columna_inexistente_falla() -> None:
    x, y, oids = _datos()
    with pytest.raises(ValueError, match="no están"):
        preparar_conjuntos(x, y, oids, columnas=["Multiband_period_g_r", "no_existe"])
