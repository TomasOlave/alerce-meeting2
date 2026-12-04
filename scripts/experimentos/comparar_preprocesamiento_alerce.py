"""Prueba, parte por parte, el preprocesamiento de AnomalyALeRCE contra el actual, en VALIDACIÓN.

El preprocesamiento del repositorio está en src/ic_project/preprocesamiento_alerce.py. El test no
se usa.

Variantes (cada una cambia UNA cosa respecto de la base, salvo las dos últimas):
  base                 140 features, log/arcsinh, recorte 1-99, mediana, z-score (el actual)
  filtro_det           train filtrado: >= 6 detecciones en g y en r
  filtro_completo      train filtrado: además magnitudes corregidas y sin detecciones dudosas
  sin_prohibidas       sin las 19 features prohibidas del repositorio que siguen en las 140
  alerce_repo_mediana  normalización del repositorio (rangos fijos, log, tanh), NaN -> mediana
  alerce_repo          normalización del repositorio con NaN -> -1.1 (como el repositorio)
  alerce_train         la misma fórmula con rangos de nuestro train (P1-P99), NaN -> -1.1
  balanceado           lotes balanceados por clase al entrenar el autoencoder y DAGMM
  repo_completo        filtro completo + sin prohibidas + alerce_repo + balanceado
  repo_adaptado        filtro completo + sin prohibidas + alerce_train + balanceado

Modelos (mismas semillas en todas las variantes, para comparar de a pares):
  GMM:     autoencoder con 3 semillas x GMM (5 componentes) con 3 semillas sobre su latente;
  DAGMM:   3 semillas, configuración del notebook (200 épocas máx., grupo = argmax de gamma);
  MCDSVDD: semilla 42 (referencia).
Métricas: ARI y NMI contra la clase en toda la validación y en la validación que pasa el filtro
completo (para comparar los filtros con la base sobre las mismas estrellas). Con filtro, el early
stopping usa la validación filtrada.

Uso:
    uv run python scripts/experimentos/comparar_preprocesamiento_alerce.py
    uv run python scripts/experimentos/comparar_preprocesamiento_alerce.py \
        --variantes base alerce_repo
Guarda results/preprocesamiento/alerce_detalle.csv (se va escribiendo) y alerce_resumen.csv.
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
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score  # noqa: E402

from ic_project.config import (  # noqa: E402
    EPOCAS_AE,
    FEATURES_EXCLUIDAS,
    N_COMPONENTES_GMM,
    RESULTADOS,
    Z_DIM,
)
from ic_project.dagmm import entrenar_dagmm, salidas_dagmm  # noqa: E402
from ic_project.datos import (  # noqa: E402
    cargar_features_y_oids,
    rutas_tablas,
    unir_features_etiquetas,
)
from ic_project.gmm import MezclaGaussianas  # noqa: E402
from ic_project.modelos import (  # noqa: E402
    asignar_mcdsvdd,
    entrenar_autoencoder,
    entrenar_mcdsvdd,
    latente,
)
from ic_project.preprocesamiento import (  # noqa: E402
    Preprocesador,
    aplicar_transformaciones_elemento,
    columnas_a_descartar,
    especificar_transformaciones,
    particionar,
)
from ic_project.preprocesamiento_alerce import (  # noqa: E402
    PreprocesadorALeRCE,
    filtro_calidad,
    sin_prohibidas,
)

SEMILLA = 42
SEMILLAS_AE = (42, 1, 2)
SEMILLAS_GMM = (42, 0, 1)
SEMILLAS_DAGMM = (42, 1, 2)

VARIANTES = {
    "base": {},
    "filtro_det": {"filtro": "det"},
    "filtro_completo": {"filtro": "completo"},
    "sin_prohibidas": {"prohibidas": True},
    "alerce_repo_mediana": {"escala": "alerce", "nan": "mediana", "rangos": "repositorio"},
    "alerce_repo": {"escala": "alerce", "nan": "constante", "rangos": "repositorio"},
    "alerce_train": {"escala": "alerce", "nan": "constante", "rangos": "train"},
    "balanceado": {"balanceado": True},
    "repo_completo": {
        "filtro": "completo", "prohibidas": True, "escala": "alerce", "nan": "constante",
        "rangos": "repositorio", "balanceado": True,
    },
    "repo_adaptado": {
        "filtro": "completo", "prohibidas": True, "escala": "alerce", "nan": "constante",
        "rangos": "train", "balanceado": True,
    },
}


def preparar(partes: dict, cols: list[str], mascaras: dict, opciones: dict) -> dict:
    """Arma x_train (solo las filas que pasan el filtro, si hay) y x_val (toda la validación) con
    el preprocesamiento de la variante, ajustado solo con ese train."""
    if opciones.get("prohibidas"):
        cols = sin_prohibidas(cols)
    filtro = opciones.get("filtro")
    m_tr = mascaras["train"][filtro] if filtro else np.ones(len(partes["y_train"]), bool)
    m_va = mascaras["val"][filtro] if filtro else np.ones(len(partes["y_val"]), bool)
    tr = partes["x_train"][cols][m_tr]
    va = partes["x_val"][cols]
    if opciones.get("escala", "actual") == "actual":
        spec = especificar_transformaciones(tr)
        tr, va = (aplicar_transformaciones_elemento(f, spec) for f in (tr, va))
        prep = Preprocesador().ajustar(tr)
    else:
        prep = PreprocesadorALeRCE(nan=opciones["nan"], rangos=opciones["rangos"]).ajustar(tr)
    return {
        "x_train": prep.transformar(tr).to_numpy(np.float32),
        "x_val": prep.transformar(va).to_numpy(np.float32),
        "y_train": partes["y_train"].to_numpy()[m_tr],
        "y_val": partes["y_val"].to_numpy(),
        "val_entreno": m_va,  # filas de validación para el early stopping
    }


def metricas(y: np.ndarray, pred: np.ndarray, subconjuntos: dict) -> dict:
    out = {}
    for nombre, m in subconjuntos.items():
        sufijo = "" if nombre == "todas" else f"_{nombre}"
        out[f"ari{sufijo}"] = adjusted_rand_score(y[m], pred[m])
        out[f"nmi{sufijo}"] = normalized_mutual_info_score(y[m], pred[m])
    return out


def evaluar(nombre: str, c: dict, opciones: dict, subconjuntos: dict, args) -> list[dict]:
    y_tr, y_va = c["y_train"], c["y_val"]
    x_va_es = c["x_val"][c["val_entreno"]]
    clases = sorted(set(y_tr))
    mapa = {k: i for i, k in enumerate(clases)}
    y_tr_i = np.array([mapa[k] for k in y_tr])
    y_va_i = np.array([mapa[k] for k in y_va])
    balanceo = y_tr_i if opciones.get("balanceado") else None
    base = {"variante": nombre, "n_features": c["x_train"].shape[1], "n_train": len(y_tr)}
    filas = []

    for s_ae in args.semillas_ae:
        t0 = time.perf_counter()
        ae, hist = entrenar_autoencoder(
            c["x_train"], x_va_es, z_dim=Z_DIM, n_epocas=EPOCAS_AE, semilla=s_ae,
            clases_balanceo=balanceo,
        )
        z_tr, z_va = latente(ae, c["x_train"]), latente(ae, c["x_val"])
        for s_gmm in SEMILLAS_GMM:
            pred = MezclaGaussianas(N_COMPONENTES_GMM, n_init=5, random_state=s_gmm).fit(
                z_tr).predict(z_va)
            filas.append({**base, "modelo": "GMM", "semilla": f"{s_ae}-{s_gmm}",
                          **metricas(y_va, pred, subconjuntos), "epocas": len(hist.val),
                          "segundos": time.perf_counter() - t0})
        if s_ae == SEMILLA and not args.sin_mcdsvdd:
            t0 = time.perf_counter()
            mcd, hist_mcd = entrenar_mcdsvdd(
                c["x_train"], y_tr_i, x_va_es, y_va_i[c["val_entreno"]], autoencoder=ae,
                z_dim=Z_DIM, semilla=s_ae,
            )
            pred = np.array(clases)[asignar_mcdsvdd(mcd, c["x_val"])]
            filas.append({**base, "modelo": "MCDSVDD", "semilla": str(s_ae),
                          **metricas(y_va, pred, subconjuntos), "epocas": len(hist_mcd.val),
                          "segundos": time.perf_counter() - t0})

    for s in args.semillas_dagmm:
        t0 = time.perf_counter()
        dagmm, hist = entrenar_dagmm(
            c["x_train"], x_va_es, n_componentes=N_COMPONENTES_GMM, z_dim=Z_DIM,
            n_epocas=args.epocas_dagmm, semilla=s, clases_balanceo=balanceo,
        )
        pred = salidas_dagmm(dagmm, c["x_val"])["gamma"].argmax(axis=1)
        filas.append({**base, "modelo": "DAGMM", "semilla": str(s),
                      **metricas(y_va, pred, subconjuntos), "epocas": len(hist.val),
                      "grupos_usados": int(len(np.unique(pred))),
                      "segundos": time.perf_counter() - t0})
    return filas


def resumir(detalle: pd.DataFrame) -> pd.DataFrame:
    """Media por variante y modelo, diferencia con la base (pareada por semilla) y en cuántas
    semillas la variante supera a la base."""
    claves = ["modelo", "semilla"]
    base = detalle[detalle["variante"] == "base"].set_index(claves)
    filas = []
    for (variante, modelo), g in detalle.groupby(["variante", "modelo"], sort=False):
        g = g.set_index(claves)
        b = base.loc[base.index.intersection(g.index)]
        fila = {"variante": variante, "modelo": modelo, "n_features": g["n_features"].iloc[0],
                "n_train": g["n_train"].iloc[0], "n_semillas": len(g)}
        for m in ("ari", "nmi", "ari_filtradas", "nmi_filtradas"):
            fila[m] = g[m].mean()
            if m == "ari":
                fila["ari_desv"] = g[m].std()
            if len(b):
                dif = g.loc[b.index, m] - b[m]
                fila[f"dif_{m}"] = dif.mean()
                fila[f"mejora_{m}"] = f"{int((dif > 0).sum())}/{len(dif)}"
        filas.append(fila)
    return pd.DataFrame(filas)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--variantes", nargs="*", default=list(VARIANTES), choices=list(VARIANTES))
    parser.add_argument("--semillas-ae", type=int, nargs="*", default=list(SEMILLAS_AE))
    parser.add_argument("--semillas-dagmm", type=int, nargs="*", default=list(SEMILLAS_DAGMM))
    parser.add_argument("--epocas-dagmm", type=int, default=200)
    parser.add_argument("--sin-mcdsvdd", action="store_true")
    parser.add_argument("--sufijo", default="", help="para no pisar los resultados completos")
    args = parser.parse_args()

    df_features, df_oids = cargar_features_y_oids()
    x, oids, y = unir_features_etiquetas(df_features, df_oids)
    lcs = pd.read_parquet(rutas_tablas()["lcs"], columns=["oid", "fid", "corrected", "dubious"])
    lcs = lcs[lcs["oid"].isin(set(oids))]
    pasa = {
        "det": pd.Series(filtro_calidad(x, oids), index=oids.to_numpy()),
        "completo": pd.Series(filtro_calidad(x, oids, lcs), index=oids.to_numpy()),
    }
    partes = particionar(x, y, oids, semilla=SEMILLA)
    mascaras = {
        s: {k: v.loc[partes[f"oid_{s}"]].to_numpy() for k, v in pasa.items()}
        for s in ("train", "val")
    }
    subconjuntos = {"todas": np.ones(len(partes["y_val"]), bool),
                    "filtradas": mascaras["val"]["completo"]}
    cols = [c for c in x.columns
            if c not in columnas_a_descartar(x.columns) and c not in FEATURES_EXCLUIDAS]
    conteo = pd.DataFrame({
        "train": partes["y_train"].value_counts(),
        "train filtro det": partes["y_train"][mascaras["train"]["det"]].value_counts(),
        "train filtro completo": partes["y_train"][mascaras["train"]["completo"]].value_counts(),
        "val": partes["y_val"].value_counts(),
        "val filtro completo": partes["y_val"][mascaras["val"]["completo"]].value_counts(),
    })
    print(f"{len(cols)} features (sin prohibidas: {len(sin_prohibidas(cols))})")
    print(conteo.to_string(), "\n", flush=True)

    salida = RESULTADOS / "preprocesamiento"
    salida.mkdir(parents=True, exist_ok=True)
    ruta_detalle = salida / f"alerce_detalle{args.sufijo}.csv"
    filas: list[dict] = []
    for nombre in args.variantes:
        t0 = time.perf_counter()
        opciones = VARIANTES[nombre]
        c = preparar(partes, cols, mascaras, opciones)
        nuevas = evaluar(nombre, c, opciones, subconjuntos, args)
        filas.extend(nuevas)
        pd.DataFrame(filas).to_csv(ruta_detalle, index=False)
        t = pd.DataFrame(nuevas).groupby("modelo")[["ari", "nmi"]].mean()
        texto = " | ".join(f"{m} ARI {r.ari:.3f} NMI {r.nmi:.3f}" for m, r in t.iterrows())
        print(f"{nombre:20s} {c['x_train'].shape} | {texto} | {time.perf_counter() - t0:.0f}s",
              flush=True)

    resumen = resumir(pd.DataFrame(filas))
    resumen.to_csv(salida / f"alerce_resumen{args.sufijo}.csv", index=False)
    pd.set_option("display.width", 250)
    for modelo, g in resumen.groupby("modelo", sort=False):
        print(f"\n=== {modelo} (validación; dif = variante - base, pareado por semilla)")
        print(g.drop(columns="modelo").round(3).to_string(index=False))
    print(f"\nTablas en {salida}")


if __name__ == "__main__":
    main()
