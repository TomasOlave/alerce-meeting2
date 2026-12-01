"""Clustering en test sobre las MISMAS estrellas (filtro de >= 6 detecciones en g y en r):
preprocesamiento "actual" contra el del repositorio ("alerce"). Solo GMM y MCDSVDD.

El preprocesamiento del repositorio filtra estrellas, así que su test es más fácil; esta
comparación separa el efecto del filtro del efecto de la normalización.
Guarda results/clustering_mismas_estrellas.csv.
"""

from pathlib import Path

import np_modelos as M
import numpy as np
import pandas as pd
from comun import RAIZ, cargar

from ic_project.clustering import ajustar_gmm, metricas_espacio
from ic_project.preprocesamiento import preparar_conjuntos
from ic_project.preprocesamiento_alerce import pasa_detecciones

x, oids, y = cargar()
pasa = pasa_detecciones(x)
x, oids, y = (v[pasa].reset_index(drop=True) for v in (x, oids, y))

filas = {}
for metodo in ("actual", "alerce"):
    c, _, _ = preparar_conjuntos(x, y, oids, solo_periodo_color=False, metodo=metodo)
    y_tr, y_va, y_te = (c[f"y_{s}"].to_numpy() for s in ("train", "val", "test"))
    clases = sorted(set(y_tr))
    mapa = {k: i for i, k in enumerate(clases)}
    y_tr_i = np.array([mapa[v] for v in y_tr])
    y_va_i = np.array([mapa[v] for v in y_va])

    ae, _ = M.entrenar_ae(c["x_train"], c["x_val"], z=10)
    z_te = ae.latente(c["x_test"])
    gmm = ajustar_gmm(ae.latente(c["x_train"]), 5, semilla=42)
    filas[f"GMM ({metodo})"] = metricas_espacio(z_te, gmm.predict(z_te), y_te)

    mcd, _ = M.entrenar_mcdsvdd(ae, c["x_train"], y_tr_i, c["x_val"], y_va_i)
    pred = np.array(clases)[mcd.asignar(c["x_test"])]
    filas[f"MCDSVDD ({metodo})"] = metricas_espacio(mcd.latente(c["x_test"]), pred, y_te)
    print(metodo, c["x_train"].shape, flush=True)

tabla = pd.DataFrame(filas).T[["ari", "nmi", "silhouette_clases"]].round(3)
print(tabla)
(Path(RAIZ) / "results").mkdir(exist_ok=True)
tabla.to_csv(Path(RAIZ) / "results" / "clustering_mismas_estrellas.csv")
