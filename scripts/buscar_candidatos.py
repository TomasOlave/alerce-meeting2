"""Puntúa todas las estrellas con validación cruzada (MCDSVDD, GMM y DAGMM del detector final).

Cada estrella recibe el puntaje de un modelo entrenado sin ella (ver src/ic_project/candidatos.py).
MCDSVDD se entrena con 5 semillas para medir la estabilidad. Tarda cerca de 40 minutos en CPU.

Uso:
    uv run python scripts/buscar_candidatos.py
    uv run python scripts/buscar_candidatos.py --semillas 42 --folds 5   # rápido, sin estabilidad

Guarda resultados/principal/puntajes_validacion_cruzada.csv, que es lo que lee el notebook
(sección 3).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ic_project.candidatos import SEMILLAS_MCDSVDD, puntuar_validacion_cruzada  # noqa: E402
from ic_project.config import RESULTADOS_PRINCIPAL  # noqa: E402
from ic_project.datos import cargar_features_y_oids, unir_features_etiquetas  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--semillas", type=int, nargs="+", default=list(SEMILLAS_MCDSVDD),
                        help="semillas de MCDSVDD; la primera es la principal")
    args = parser.parse_args()

    df_features, df_oids = cargar_features_y_oids()
    x, oids, y = unir_features_etiquetas(df_features, df_oids)
    puntajes = puntuar_validacion_cruzada(
        x, y.to_numpy(), n_folds=args.folds, semillas_mcdsvdd=args.semillas
    )
    puntajes.insert(0, "oid", oids.reset_index(drop=True).to_numpy()[puntajes["indice"]])
    RESULTADOS_PRINCIPAL.mkdir(parents=True, exist_ok=True)
    ruta = RESULTADOS_PRINCIPAL / "puntajes_validacion_cruzada.csv"
    puntajes.drop(columns="indice").to_csv(ruta, index=False)
    for detector in ("mcd", "gmm", "dagmm"):
        n = int(puntajes[f"{detector}_anomalia"].sum())
        print(f"{detector}: {n} anomalias de {len(puntajes)}")
    print(f"Puntajes en {ruta}")


if __name__ == "__main__":
    main()
