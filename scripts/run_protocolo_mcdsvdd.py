"""Evalúa los detectores con el protocolo de Pérez-Carrasco et al. (2023): una clase como anomalía.

Para cada clase y cada uno de los 5 folds: se entrenan los modelos sin esa clase, y se mide el
AUROC para encontrarla en un test con 10% de anomalías. Ver src/ic_project/protocolo.py.

--features final (por defecto) corre el detector final: MCDSVDD y el autoencoder con las 140
features, GMM y DAGMM con las 30 de Sánchez-Sáez et al. (2021) (FEATURES_GMM_DAGMM). Son dos
corridas (cerca de dos horas en CPU) y el resultado se guarda en
resultados/principal/protocolo_por_fold.csv, que es lo que lee el notebook.

Las demás opciones sirven para las estrategias probadas (resultados/estrategias_probadas/):
- --features todas (158), pipeline (140), top30_periodico (las 30 del paper) o top30_propio (las
  30 que elige en cada fold un random forest balanceado ajustado con el train de ese fold, sin la
  clase anómala, entre las 140 y los colores WISE: importancia.ranking_balanceado);
- --con-gmm y --con-dagmm agregan el GMM (-log-verosimilitud sobre el latente del autoencoder) y
  DAGMM (energía); --sin-mcdsvdd no entrena MCDSVDD (más rápido);
- --filtro usa solo los objetos que pasan los criterios de calidad del código del paper
  (detecciones: al menos 6 en g y en r; completo: además, magnitudes corregidas en las dos bandas
  y ninguna detección dudosa);
- --preprocesamiento elige "actual" o "alerce" (AnomalyALeRCE) para todas y pipeline.

Uso:
    uv run python scripts/run_protocolo_mcdsvdd.py
    uv run python scripts/run_protocolo_mcdsvdd.py --features pipeline --con-gmm --con-dagmm
    uv run python scripts/run_protocolo_mcdsvdd.py --features todas --filtro detecciones
    uv run python scripts/run_protocolo_mcdsvdd.py --folds 2 --clases DSCT LPV

Fuera de --features final, guarda en results/protocolo_mcdsvdd[...]/ el AUROC y el AUPRC de cada
fold (auroc_por_fold.csv) y el resumen por clase (resumen.csv y resumen_auprc.csv).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from ic_project.config import (  # noqa: E402
    COLUMNAS_WISE,
    FEATURES_EXCLUIDAS,
    PREPROCESAMIENTO,
    RESULTADOS,
    RESULTADOS_PRINCIPAL,
    TOP30_PERIODICO_SANCHEZ_SAEZ,
    Z_DIM,
)
from ic_project.datos import (  # noqa: E402
    cargar_features_y_oids,
    rutas_tablas,
    unir_features_etiquetas,
)
from ic_project.importancia import ranking_balanceado  # noqa: E402
from ic_project.preprocesamiento import columnas_a_descartar  # noqa: E402
from ic_project.protocolo import (  # noqa: E402
    correr_protocolo,
    correr_protocolo_final,
    filtro_detecciones,
    filtro_flags,
    resumir_protocolo,
)


def imprimir_resumen(resultados: pd.DataFrame) -> None:
    print("\nAUROC por clase anómala (media y desviación sobre folds) y Tabla 1 del paper:")
    print(resumir_protocolo(resultados).round(3).to_string())
    print("\nAUPRC por clase anómala (al azar da 0.1, la fracción de anomalías en TS2):")
    print(resumir_protocolo(resultados, metrica="auprc").round(3).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--clases", nargs="*", default=None, help="por defecto, las cinco")
    parser.add_argument("--z-dim", type=int, default=Z_DIM)
    parser.add_argument(
        "--filtro", choices=("ninguno", "detecciones", "completo"), default="ninguno"
    )
    parser.add_argument(
        "--features", choices=("final", "todas", "pipeline", "top30_periodico", "top30_propio"),
        default="final",
    )
    parser.add_argument(
        "--preprocesamiento", choices=("actual", "alerce"), default=PREPROCESAMIENTO,
        help="no se usa con --features final ni top30_* (siempre 'actual')",
    )
    parser.add_argument("--con-gmm", action="store_true")
    parser.add_argument("--con-dagmm", action="store_true")
    parser.add_argument("--sin-mcdsvdd", action="store_true")
    args = parser.parse_args()

    df_features, df_oids = cargar_features_y_oids()
    x, oids, y = unir_features_etiquetas(df_features, df_oids)
    if args.features == "final":
        if args.filtro != "ninguno":
            parser.error("--features final no usa --filtro")
        resultados = correr_protocolo_final(
            x, y.to_numpy(), clases=args.clases, n_folds=args.folds, z_dim=args.z_dim
        )
        RESULTADOS_PRINCIPAL.mkdir(parents=True, exist_ok=True)
        ruta = RESULTADOS_PRINCIPAL / "protocolo_por_fold.csv"
        resultados.to_csv(ruta, index=False)
        imprimir_resumen(resultados)
        print(f"\nResultados en {ruta}")
        return

    sufijo = "" if args.filtro == "ninguno" else f"_filtro_{args.filtro}"
    if args.features == "pipeline":
        sufijo += "_140features"
    elif args.features.startswith("top30"):
        sufijo += f"_{args.features}"
    if not args.features.startswith("top30") and args.preprocesamiento != PREPROCESAMIENTO:
        sufijo += f"_prep_{args.preprocesamiento}"
    if args.sin_mcdsvdd:
        sufijo += "_sin_mcdsvdd"
    extras = {"gmm": args.con_gmm, "dagmm": args.con_dagmm}
    if any(extras.values()):
        sufijo += "_con" + "".join(f"_{nombre}" for nombre, activo in extras.items() if activo)
    salida = RESULTADOS / f"protocolo_mcdsvdd{sufijo}"
    salida.mkdir(parents=True, exist_ok=True)

    if args.filtro != "ninguno":
        pasa = filtro_detecciones(x)
        if args.filtro == "completo":
            columnas = ["oid", "fid", "corrected", "dubious"]
            lcs = pd.read_parquet(rutas_tablas()["lcs"], columns=columnas)
            pasa = pasa & filtro_flags(oids, lcs[lcs["oid"].isin(set(oids))])
        conteo = pd.DataFrame({"total": y.value_counts(), "pasan": y[pasa].value_counts()})
        conteo["%"] = (100 * conteo["pasan"] / conteo["total"]).round(1)
        print(f"filtro {args.filtro}: pasan {pasa.sum()} de {len(y)} objetos")
        print(conteo.to_string(), "\n")
        x, y = x[pasa].reset_index(drop=True), y[pasa].reset_index(drop=True)

    columnas = None
    if args.features == "top30_periodico":
        columnas = TOP30_PERIODICO_SANCHEZ_SAEZ
    elif args.features == "top30_propio":
        descartar = set(columnas_a_descartar(x.columns)) | set(FEATURES_EXCLUIDAS)
        candidatas = [c for c in x.columns if c not in descartar] + list(COLUMNAS_WISE)

        def columnas(x_train: pd.DataFrame, y_train) -> list[str]:
            return ranking_balanceado(x_train[candidatas], y_train, n=30)

    resultados = correr_protocolo(
        x, y.to_numpy(), clases=args.clases, n_folds=args.folds, z_dim=args.z_dim,
        excluir=FEATURES_EXCLUIDAS if args.features == "pipeline" else (),
        con_gmm=args.con_gmm, con_dagmm=args.con_dagmm,
        metodo=args.preprocesamiento, columnas=columnas, con_mcdsvdd=not args.sin_mcdsvdd,
    )
    resultados.to_csv(salida / "auroc_por_fold.csv", index=False)
    resumir_protocolo(resultados).to_csv(salida / "resumen.csv")
    resumir_protocolo(resultados, metrica="auprc").to_csv(salida / "resumen_auprc.csv")
    imprimir_resumen(resultados)
    print(f"\nResultados en {salida}")


if __name__ == "__main__":
    main()
