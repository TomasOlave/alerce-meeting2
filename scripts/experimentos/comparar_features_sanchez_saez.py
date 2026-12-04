"""Prueba en VALIDACIÓN el manejo de datos de Sánchez-Sáez et al. (2021, AJ 161, 141) para el GMM
y DAGMM. El test no se usa.

El clasificador de curvas de luz de ALeRCE usa 152 features; la Tabla 5 del paper lista las 30 más
importantes de cada clasificador y la columna "Periodic" es la que separa nuestras cinco clases
(TOP30_PERIODICO_SANCHEZ_SAEZ en config.py; incluye seis colores AllWISE que el pipeline descarta).
Otras decisiones del paper sobre los datos que se prueban:
- AllWISE: el paper dice que los colores WISE mejoran la separación y prueba un modelo sin ellos
  (sección 5.1.2);
- ranking de features con un random forest balanceado (su BRF) y features faltantes = -999: se
  repite con nuestro train para elegir nuestras propias 30 (sklearn no trae el BRF de
  imbalanced-learn; se usa class_weight="balanced_subsample");
- excluye la magnitud media como feature (sección 3);
- valor faltante = -999: aquí, para una red, un valor fuera del rango de cada feature;
- filtro de >= 6 detecciones en g o en r: lo pasan las 8419 estrellas, así que no cambia nada.

Variantes (todas con el preprocesamiento "actual": log/arcsinh, recorte 1-99, mediana y z-score,
ajustados solo con train, salvo donde se dice):
  base_140               las 140 features del pipeline (referencia)
  top30_periodico        las 30 de la Tabla 5 (columna Periodic)
  top30_periodico_sin_wise  las 24 de esas 30 que no son AllWISE
  base_140_con_wise      las 140 + los 6 colores AllWISE
  top30_propio           las 30 más importantes de un random forest balanceado en nuestro train
                         (entre las 140 + WISE; NaN = -999 como el paper)
  base_140_sin_magnitudes  las 140 sin magnitudes aparentes (el paper excluye la magnitud media)
  top30_periodico_centinela  top30_periodico con NaN = un valor bajo el mínimo de train de cada
                         feature (en vez de la mediana), como el -999 del paper

Modelos (mismas semillas en todas las variantes, para comparar de a pares con la base):
  GMM:        autoencoder (3 semillas) y GMM de 5 componentes (3 semillas) sobre su latente;
  DAGMM:      3 semillas, 200 épocas como máximo, grupo = argmax de gamma;
  GMM directo: GMM sobre las features preprocesadas, sin autoencoder (solo con <= 40 features).
Métricas en validación: ARI y NMI contra la clase; también F1 macro de un random forest como
referencia de cuánta información de la clase conservan las features.

Uso:
    uv run python scripts/experimentos/comparar_features_sanchez_saez.py
    uv run python scripts/experimentos/comparar_features_sanchez_saez.py \
        --variantes base_140 top30_periodico
    uv run python scripts/experimentos/comparar_features_sanchez_saez.py --conjunto test \
        --variantes ...
Guarda results/features_sanchez_saez/detalle.csv (se va escribiendo) y resumen.csv (con
--conjunto test, detalle_test.csv y resumen_test.csv).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from ic_project.config import (  # noqa: E402
    COLUMNAS_WISE,
    EPOCAS_AE,
    FEATURES_EXCLUIDAS,
    N_COMPONENTES_GMM,
    RESULTADOS,
    TOP30_PERIODICO_SANCHEZ_SAEZ,
    Z_DIM,
)
from ic_project.dagmm import entrenar_dagmm, salidas_dagmm  # noqa: E402
from ic_project.datos import cargar_features_y_oids, unir_features_etiquetas  # noqa: E402
from ic_project.gmm import MezclaGaussianas  # noqa: E402
from ic_project.importancia import ranking_balanceado  # noqa: E402
from ic_project.modelos import entrenar_autoencoder, latente  # noqa: E402
from ic_project.preprocesamiento import (  # noqa: E402
    aplicar_transformaciones_elemento,
    columnas_a_descartar,
    especificar_transformaciones,
    particionar,
    preparar_conjuntos,
)

SEMILLA = 42
SEMILLAS_AE = (42, 1, 2)
SEMILLAS_GMM = (42, 0, 1)
SEMILLAS_DAGMM = (42, 1, 2)
SPLITS = ("train", "val", "test")
MAX_FEATURES_GMM_DIRECTO = 40

# hiperparámetros del random forest de referencia (los de comparar_preprocesamiento.py)
RF = {
    "n_estimators": 200, "max_depth": 16, "min_samples_split": 2, "min_samples_leaf": 2,
    "max_features": "sqrt", "class_weight": "balanced", "random_state": SEMILLA, "n_jobs": -1,
}
# magnitudes aparentes (el paper excluye la magnitud media para no sesgar por brillo)
FAMILIAS_MAGNITUD = ("Mean", "mean_mag", "min_mag", "first_mag")

VARIANTES = (
    "base_140",
    "top30_periodico",
    "top30_periodico_sin_wise",
    "base_140_con_wise",
    "top30_propio",
    "base_140_sin_magnitudes",
    "top30_periodico_centinela",
)


def columnas_140(columnas: pd.Index) -> list[str]:
    descartar = set(columnas_a_descartar(columnas)) | set(FEATURES_EXCLUIDAS)
    return [c for c in columnas if c not in descartar]


def candidatas_ranking(columnas: pd.Index) -> list[str]:
    """Las 140 features del pipeline más los 6 colores AllWISE."""
    return columnas_140(columnas) + list(COLUMNAS_WISE)


def es_magnitud(columna: str) -> bool:
    return any(columna == f"{f}_g" or columna == f"{f}_r" for f in FAMILIAS_MAGNITUD)


def top30_propio(x: pd.DataFrame, y: pd.Series, oids: pd.Series) -> list[str]:
    """Las 30 features más importantes de un random forest balanceado ajustado SOLO con el train
    de la partición del pipeline, entre las 140 + WISE (importancia.ranking_balanceado)."""
    partes = particionar(x[candidatas_ranking(x.columns)], y, oids, semilla=SEMILLA)
    y_train = partes["y_train"].to_numpy()
    return ranking_balanceado(partes["x_train"], y_train, n=30, semilla=SEMILLA)


def preparar_centinela(
    x: pd.DataFrame, y: pd.Series, oids: pd.Series, columnas: list[str]
) -> dict:
    """Como el preprocesamiento actual, pero los NaN no se rellenan con la mediana: después del
    recorte (1-99) y del z-score (media y desviación de train sin NaN), cada NaN pasa a ser el
    mínimo de train de esa feature menos 1, un valor fuera del rango observado (el -999 del paper,
    a una escala que una red puede usar)."""
    partes = particionar(x[columnas], y, oids, semilla=SEMILLA)
    spec = especificar_transformaciones(partes["x_train"])
    frames = {s: aplicar_transformaciones_elemento(partes[f"x_{s}"], spec) for s in SPLITS}
    inf, sup = frames["train"].quantile(0.01), frames["train"].quantile(0.99)
    recortado = {s: f.clip(lower=inf, upper=sup, axis=1) for s, f in frames.items()}
    media = recortado["train"].mean()
    escala = recortado["train"].std(ddof=0).replace(0, 1.0).fillna(1.0)
    z = {s: (f - media) / escala for s, f in recortado.items()}
    centinela = z["train"].min() - 1.0
    salida = {f"x_{s}": z[s].fillna(centinela).to_numpy(np.float32) for s in SPLITS}
    for s in SPLITS:
        salida[f"y_{s}"] = partes[f"y_{s}"]
        salida[f"oid_{s}"] = partes[f"oid_{s}"]
    return salida


def preparar(nombre: str, x: pd.DataFrame, y: pd.Series, oids: pd.Series) -> tuple[dict, list]:
    """Conjuntos de la variante y la lista de features que usa."""
    c140 = columnas_140(x.columns)
    if nombre == "base_140":
        conjuntos, _, descartadas = preparar_conjuntos(
            x, y, oids, semilla=SEMILLA, solo_periodo_color=False, metodo="actual"
        )
        return conjuntos, [c for c in x.columns if c not in descartadas]
    columnas = {
        "top30_periodico": list(TOP30_PERIODICO_SANCHEZ_SAEZ),
        "top30_periodico_sin_wise": [
            c for c in TOP30_PERIODICO_SANCHEZ_SAEZ if c not in COLUMNAS_WISE
        ],
        "base_140_con_wise": candidatas_ranking(x.columns),
        "base_140_sin_magnitudes": [c for c in c140 if not es_magnitud(c)],
        "top30_periodico_centinela": list(TOP30_PERIODICO_SANCHEZ_SAEZ),
    }
    if nombre == "top30_propio":
        columnas["top30_propio"] = top30_propio(x, y, oids)
    cols = columnas[nombre]
    if nombre == "top30_periodico_centinela":
        return preparar_centinela(x, y, oids, cols), cols
    conjuntos, _, _ = preparar_conjuntos(x, y, oids, semilla=SEMILLA, columnas=cols)
    return conjuntos, cols


def metricas(y: np.ndarray, pred: np.ndarray) -> dict:
    return {
        "ari": adjusted_rand_score(y, pred),
        "nmi": normalized_mutual_info_score(y, pred),
        "grupos_usados": int(len(np.unique(pred))),
    }


def evaluar(nombre: str, c: dict, args) -> list[dict]:
    """Entrena con train (early stopping con validación) y mide en `args.conjunto`."""
    x_tr, x_es = c["x_train"], c["x_val"]
    x_va = c[f"x_{args.conjunto}"]
    y_tr, y_va = c["y_train"].to_numpy(), c[f"y_{args.conjunto}"].to_numpy()
    rf = RandomForestClassifier(**RF).fit(x_tr, y_tr)
    base = {
        "variante": nombre,
        "n_features": x_tr.shape[1],
        "f1_rf": f1_score(y_va, rf.predict(x_va), average="macro"),
    }
    filas = []
    for s_ae in args.semillas_ae:
        t0 = time.perf_counter()
        ae, hist = entrenar_autoencoder(x_tr, x_es, z_dim=Z_DIM, n_epocas=EPOCAS_AE, semilla=s_ae)
        z_tr, z_va = latente(ae, x_tr), latente(ae, x_va)
        silueta = silhouette_score(z_va, y_va)
        for s_gmm in SEMILLAS_GMM:
            pred = MezclaGaussianas(N_COMPONENTES_GMM, n_init=5, random_state=s_gmm).fit(
                z_tr).predict(z_va)
            filas.append({**base, "modelo": "GMM", "semilla": f"{s_ae}-{s_gmm}",
                          **metricas(y_va, pred), "silhouette_clases": silueta,
                          "mse_val": min(hist.val), "epocas": len(hist.val),
                          "segundos": time.perf_counter() - t0})

    if x_tr.shape[1] <= MAX_FEATURES_GMM_DIRECTO:
        for s_gmm in SEMILLAS_GMM:
            t0 = time.perf_counter()
            pred = MezclaGaussianas(N_COMPONENTES_GMM, n_init=5, random_state=s_gmm).fit(
                x_tr.astype(np.float64)).predict(x_va.astype(np.float64))
            filas.append({**base, "modelo": "GMM directo", "semilla": str(s_gmm),
                          **metricas(y_va, pred), "segundos": time.perf_counter() - t0})

    for s in args.semillas_dagmm:
        t0 = time.perf_counter()
        dagmm, hist = entrenar_dagmm(
            x_tr, x_es, n_componentes=N_COMPONENTES_GMM, z_dim=Z_DIM,
            n_epocas=args.epocas_dagmm, semilla=s,
        )
        pred = salidas_dagmm(dagmm, x_va)["gamma"].argmax(axis=1)
        filas.append({**base, "modelo": "DAGMM", "semilla": str(s), **metricas(y_va, pred),
                      "epocas": len(hist.val), "segundos": time.perf_counter() - t0})
    return filas


def resumir(detalle: pd.DataFrame) -> pd.DataFrame:
    """Media por variante y modelo, diferencia con la base pareada por semilla y en cuántas
    semillas la variante supera a la base."""
    claves = ["modelo", "semilla"]
    base = detalle[detalle["variante"] == "base_140"].set_index(claves)
    filas = []
    for (variante, modelo), g in detalle.groupby(["variante", "modelo"], sort=False):
        g = g.set_index(claves)
        b = base.loc[base.index.intersection(g.index)]
        fila = {"variante": variante, "modelo": modelo, "n_features": g["n_features"].iloc[0],
                "n_semillas": len(g), "f1_rf": g["f1_rf"].iloc[0]}
        for m in ("ari", "nmi"):
            fila[m] = g[m].mean()
            fila[f"{m}_desv"] = g[m].std()
            if len(b):
                dif = g.loc[b.index, m] - b[m]
                fila[f"dif_{m}"] = dif.mean()
                fila[f"mejora_{m}"] = f"{int((dif > 0).sum())}/{len(dif)}"
        fila["grupos_usados"] = g["grupos_usados"].mean()
        if "silhouette_clases" in g and g["silhouette_clases"].notna().any():
            fila["silhouette_clases"] = g["silhouette_clases"].mean()
        filas.append(fila)
    return pd.DataFrame(filas)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--variantes", nargs="*", default=list(VARIANTES), choices=VARIANTES)
    parser.add_argument("--semillas-ae", type=int, nargs="*", default=list(SEMILLAS_AE))
    parser.add_argument("--semillas-dagmm", type=int, nargs="*", default=list(SEMILLAS_DAGMM))
    parser.add_argument("--epocas-dagmm", type=int, default=200)
    parser.add_argument("--sufijo", default="", help="para no pisar los resultados completos")
    parser.add_argument(
        "--conjunto", choices=("val", "test"), default="val",
        help="dónde se mide; test solo para la configuración ya elegida en validación",
    )
    args = parser.parse_args()
    if args.conjunto == "test" and not args.sufijo:
        args.sufijo = "_test"

    df_features, df_oids = cargar_features_y_oids()
    x, oids, y = unir_features_etiquetas(df_features, df_oids)
    pasa_o = (x["n_det_g"].fillna(0) >= 6) | (x["n_det_r"].fillna(0) >= 6)
    print(f"filtro del paper (>= 6 detecciones en g o en r): pasan {pasa_o.sum()} de {len(x)}\n")

    salida = RESULTADOS / "features_sanchez_saez"
    salida.mkdir(parents=True, exist_ok=True)
    ruta_detalle = salida / f"detalle{args.sufijo}.csv"
    filas: list[dict] = []
    usadas: dict[str, list[str]] = {}
    for nombre in args.variantes:
        t0 = time.perf_counter()
        c, cols = preparar(nombre, x, y, oids)
        usadas[nombre] = cols
        if nombre in ("top30_propio", "base_140_sin_magnitudes"):
            print(f"{nombre}: {cols if nombre == 'top30_propio' else len(cols)}", flush=True)
        nuevas = evaluar(nombre, c, args)
        filas.extend(nuevas)
        pd.DataFrame(filas).to_csv(ruta_detalle, index=False)
        t = pd.DataFrame(nuevas).groupby("modelo", sort=False)[["ari", "nmi"]].mean()
        texto = " | ".join(f"{m} ARI {r.ari:.3f} NMI {r.nmi:.3f}" for m, r in t.iterrows())
        print(f"{nombre:26s} {c['x_train'].shape[1]:3d} feat | F1 RF {nuevas[0]['f1_rf']:.3f} | "
              f"{texto} | {time.perf_counter() - t0:.0f}s", flush=True)

    pd.Series({k: " ".join(v) for k, v in usadas.items()}).to_csv(
        salida / f"features_por_variante{args.sufijo}.csv", header=["features"]
    )
    resumen = resumir(pd.DataFrame(filas))
    resumen.to_csv(salida / f"resumen{args.sufijo}.csv", index=False)
    pd.set_option("display.width", 250)
    for modelo, g in resumen.groupby("modelo", sort=False):
        print(f"\n=== {modelo} ({args.conjunto}; dif = variante - base_140, pareado por semilla)")
        print(g.drop(columns="modelo").round(3).to_string(index=False))
    print(f"\nTablas en {salida}")


if __name__ == "__main__":
    main()
