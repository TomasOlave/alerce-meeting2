"""Genera las figuras de la presentación final con el mismo pipeline del notebook detector_anomalias.

Uso (desde la raíz del repositorio):
    uv run python presentacion_final/generar_figuras/figuras_final.py . presentacion_final/figures

Reentrena los modelos de la sección 2 del notebook (autoencoders, GMM, DAGMM y MCDSVDD, semilla 42) y lee
los resultados guardados en resultados/ (protocolo del paper, puntajes de validación cruzada y candidatos).
Tarda unos 10 minutos en CPU.
"""

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
raiz = Path(sys.argv[1]).resolve()
salida = Path(sys.argv[2]).resolve()
salida.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(raiz / "src"))

import umap
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import adjusted_rand_score, roc_auc_score, roc_curve

from ic_project.anomalias import CANDIDATO, ERROR_DATOS, OTRA_CLASE, categorizar
from ic_project.config import EPOCAS_AE, FEATURES_GMM_DAGMM, N_COMPONENTES_GMM, SEMILLA, Z_DIM
from ic_project.dagmm import entrenar_dagmm, salidas_dagmm
from ic_project.gmm import MezclaGaussianas
from ic_project.modelos import asignar_mcdsvdd, entrenar_autoencoder, entrenar_mcdsvdd, latente
from ic_project.preprocesamiento import (
    aplicar_transformaciones_elemento,
    especificar_transformaciones,
    particionar,
    preparar_conjuntos,
)
from ic_project.protocolo import filtro_detecciones, resumir_protocolo
from ic_project.visualizacion import fase_plegada

AZUL = "#214796"  # color structure del template
COLORES = {"CEP": "steelblue", "DSCT": "chocolate", "EB": "mediumseagreen", "LPV": "indianred", "RRL": "magenta"}
NOMBRES = {"CEP": "Cefeida", "DSCT": "Delta Scuti", "EB": "Binaria eclipsante", "LPV": "Período largo",
           "RRL": "RR Lyrae"}
BANDAS = {1: "tab:green", 2: "tab:red"}
AZULES = LinearSegmentedColormap.from_list("azules", ["#ffffff", AZUL])
COL_MODELO = {"MCDSVDD": AZUL, "GMM": "#e08a1e", "DAGMM": "#8c5bb5", "Autoencoder": "#9a9a9a"}
COL_CATEGORIA = {CANDIDATO: "#f2b705", OTRA_CLASE: "#8c5bb5", ERROR_DATOS: "#555555"}

plt.rcParams.update(
    {
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "savefig.dpi": 220,
        "figure.dpi": 100,
    }
)


def guardar(fig, nombre):
    fig.savefig(salida / nombre, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("figura:", nombre, flush=True)


def coma(x, dec=2):
    return f"{x:.{dec}f}".replace(".", ",")


def miles(n):
    return f"{int(n):,}".replace(",", ".")


def sin_ejes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#bbbbbb")


def puntos_por_clase(ax, xy, clases, s=4, alpha=0.5):
    for clase, color in COLORES.items():
        m = clases == clase
        ax.scatter(xy[m, 0], xy[m, 1], s=s, alpha=alpha, c=color, linewidths=0, label=clase, rasterized=True)
    sin_ejes(ax)


def leyenda_clases(fig, y=-0.02, extra=()):
    manijas = [plt.Line2D([], [], marker="o", ls="", ms=4.5, color=c, label=k) for k, c in COLORES.items()]
    fig.legend(handles=manijas + list(extra), loc="lower center", ncol=len(manijas) + len(extra), frameon=False,
               bbox_to_anchor=(0.5, y), columnspacing=1.3, handletextpad=0.2)


def mapa_calor(ax, tabla, titulo, xlabel):
    frac = tabla.div(tabla.sum(axis=1), axis=0).to_numpy()
    ax.imshow(frac, cmap=AZULES, vmin=0, vmax=1, aspect="auto")
    for i in range(tabla.shape[0]):
        for j in range(tabla.shape[1]):
            ax.text(j, i, int(tabla.iat[i, j]), ha="center", va="center", fontsize=7,
                    color="white" if frac[i, j] > 0.55 else "#222222")
    ax.set_xticks(range(tabla.shape[1]), [str(c) for c in tabla.columns])
    ax.set_yticks(range(tabla.shape[0]), list(tabla.index))
    ax.set_xlabel(xlabel)
    ax.set_title(titulo)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def umap_2d(z, vecinos=20):
    return umap.UMAP(n_neighbors=vecinos, min_dist=0.1, n_components=2, random_state=42).fit_transform(z)


def per(p):
    txt = f"{p:.3f}" if p < 10 else f"{p:.1f}" if p < 100 else f"{p:.0f}"
    return "P = " + txt.replace(".", ",") + " d"


# ---------------------------------------------------------------- datos (igual que el notebook)
ruta_datos = raiz / "data" / "raw"
df_features = pd.read_parquet(ruta_datos / "features.parquet")
df_oids = pd.read_parquet(ruta_datos / "oids.parquet")
X = df_features.drop(columns="oid")
oids = df_features["oid"].reset_index(drop=True)
labels = df_features[["oid"]].merge(df_oids, on="oid", how="left")["alerceclass"].reset_index(drop=True)
conteo_clases = labels.value_counts()
print("estrellas:", len(X), "| por clase:", conteo_clases.to_dict())

conjuntos, prep, _ = preparar_conjuntos(X, labels, oids, solo_periodo_color=False)
conjuntos_30, prep_30, _ = preparar_conjuntos(X, labels, oids, columnas=list(FEATURES_GMM_DAGMM))
clases = sorted(conjuntos["y_train"].unique())
mapa = {c: i for i, c in enumerate(clases)}
y_te = conjuntos["y_test"].to_numpy()
print("features:", conjuntos["x_train"].shape[1], "y", conjuntos_30["x_train"].shape[1])

# ---------------------------------------------------------------- modelos (sección 2 del notebook)
ae, _ = entrenar_autoencoder(conjuntos["x_train"], conjuntos["x_val"], z_dim=Z_DIM, n_epocas=EPOCAS_AE, semilla=SEMILLA)
ae_30, _ = entrenar_autoencoder(conjuntos_30["x_train"], conjuntos_30["x_val"], z_dim=Z_DIM, n_epocas=EPOCAS_AE,
                                semilla=SEMILLA)
z_train_30, z_test_30 = latente(ae_30, conjuntos_30["x_train"]), latente(ae_30, conjuntos_30["x_test"])
gmm = MezclaGaussianas(n_components=N_COMPONENTES_GMM, random_state=SEMILLA, n_init=5).fit(z_train_30)
pred_gmm = gmm.predict(z_test_30)
print("GMM (30) ARI:", round(adjusted_rand_score(y_te, pred_gmm), 3), flush=True)

dagmm, _ = entrenar_dagmm(conjuntos_30["x_train"], conjuntos_30["x_val"], n_componentes=N_COMPONENTES_GMM, z_dim=Z_DIM,
                          n_epocas=200, lambda_energia=0.1, lambda_cov=0.005, semilla=SEMILLA)
salida_dagmm = salidas_dagmm(dagmm, conjuntos_30["x_test"])
pred_dagmm = salida_dagmm["gamma"].argmax(axis=1)
print("DAGMM ARI:", round(adjusted_rand_score(y_te, pred_dagmm), 3), flush=True)

y_train_i = conjuntos["y_train"].map(mapa).to_numpy()
y_val_i = conjuntos["y_val"].map(mapa).to_numpy()
mcd, _ = entrenar_mcdsvdd(conjuntos["x_train"], y_train_i, conjuntos["x_val"], y_val_i, autoencoder=ae, z_dim=Z_DIM,
                          semilla=SEMILLA)
z_mcd = latente(mcd, conjuntos["x_test"])
pred_i = asignar_mcdsvdd(mcd, conjuntos["x_test"])
pred_mcd = np.array(clases)[pred_i]
print("MCDSVDD ARI:", round(adjusted_rand_score(y_te, pred_mcd), 3), flush=True)
ari = {"GMM": adjusted_rand_score(y_te, pred_gmm), "DAGMM": adjusted_rand_score(y_te, pred_dagmm),
       "MCDSVDD": adjusted_rand_score(y_te, pred_mcd)}

# ---------------------------------------------------------------- curvas de luz de test
ELEGIDOS_CAND = ["ZTF18aaxyzjm", "ZTF18abjwwnc", "ZTF18aaxjkdz", "ZTF17aabwxlb"]  # candidatos con curva clara
ELEGIDOS_ERR = ["ZTF20aaksrbb", "ZTF18abrzezj", "ZTF18abmewxd", "ZTF18aayoaqt"]  # pocas detecciones y alias
# un candidato y un error de datos por clase, para compararlos con la curva típica de su clase
EJEMPLOS = {
    "CEP": ("ZTF18aaxjkdz", "ZTF20aaksrbb"),
    "DSCT": ("ZTF18aazwday", "ZTF21aammvnb"),
    "EB": ("ZTF18aaxyzjm", "ZTF18abmewxd"),
    "LPV": ("ZTF18aaxpmxc", "ZTF18aayoaqt"),
    "RRL": ("ZTF17aabwxlb", "ZTF19aceidea"),
}
lcs = pd.read_parquet(ruta_datos / "lcs.parquet", columns=["oid", "mjd", "fid", "magpsf_corr", "corrected", "dubious"],
                      filters=[("oid", "in", list(conjuntos["oid_test"]) + ELEGIDOS_CAND + ELEGIDOS_ERR
                                + [o for par in EJEMPLOS.values() for o in par])])
limpias = lcs[lcs["corrected"] & ~lcs["dubious"] & (lcs["magpsf_corr"] < 30)]
curvas = dict(tuple(limpias.groupby("oid")))
del lcs
periodo_de = pd.Series(X["Multiband_period_g_r"].to_numpy(), index=oids)
oid_te = conjuntos["oid_test"].to_numpy()
n_det = pd.Series({o: len(curvas[o]) if o in curvas else 0 for o in oid_te})


def curva(ax, oid, titulo, plegada=True, s=3.0, periodo=None, color_titulo="black", borde=None):
    sub = curvas.get(oid)
    periodo = periodo_de[oid] if periodo is None else periodo
    if sub is not None:
        for fid, color in BANDAS.items():
            b = sub[sub["fid"] == fid]
            mag = b["magpsf_corr"].to_numpy()
            mag = mag - np.median(mag) if len(mag) else mag  # cada banda centrada en su mediana: se ve la forma
            if plegada:
                fase = fase_plegada(b["mjd"].to_numpy(), float(periodo))
                ax.scatter(np.r_[fase, fase + 1], np.tile(mag, 2), s=s, alpha=0.55, c=color, linewidths=0,
                           rasterized=True)
            else:
                ax.scatter(b["mjd"], mag, s=s, alpha=0.55, c=color, linewidths=0, rasterized=True)
        ax.invert_yaxis()
    ax.set_title(titulo, fontsize=7.3, pad=2.5, color=color_titulo)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(borde or "#bbbbbb")
        sp.set_linewidth(1.6 if borde else 0.6)


# prototipo de cada clase: entre las 10 estrellas de test más cercanas a su centro (sin período en alias de
# 1 día), la de más detecciones
centros = mcd.centros.detach().cpu().numpy()
dist_centros = np.sqrt(((z_mcd[:, None, :] - centros[None, :, :]) ** 2).sum(axis=2))
frec_te = 1 / periodo_de[oid_te].to_numpy()
alias_te = (np.round(frec_te) >= 1) & (np.abs(frec_te - np.round(frec_te)) < 0.01)
prototipo = {}
for k, c in enumerate(clases):
    del_k = np.flatnonzero((pred_i == k) & (y_te == c) & ~alias_te)
    cercanas = del_k[np.argsort(dist_centros[del_k, k])[:10]]
    prototipo[c] = oid_te[max(cercanas, key=lambda i: n_det[oid_te[i]])]
print("prototipos:", prototipo)

# figura: una curva de luz en el tiempo y plegada (problema)
o = prototipo["RRL"]
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.0), gridspec_kw={"width_ratios": [1.6, 1]})
curva(axes[0], o, "", plegada=False)
axes[0].set_title(f"Brillo en el tiempo: {o} (RR Lyrae)", fontsize=8.5)
axes[0].set_xlabel("tiempo (días)")
axes[0].set_ylabel("brillo")
curva(axes[1], o, "")
axes[1].set_title(f"Plegada con el período ({per(periodo_de[o])})", fontsize=8.5)
axes[1].set_xlabel("fase (dos ciclos)")
fig.tight_layout(w_pad=1.5)
guardar(fig, "curva_ejemplo.png")

# figura: las cinco clases (datos)
fig, axes = plt.subplots(1, 5, figsize=(6.9, 1.85))
for ax, c in zip(axes, clases):
    o = prototipo[c]
    curva(ax, o, f"{NOMBRES[c]} ({c})\n{miles(conteo_clases[c])} estrellas\n{per(periodo_de[o])}", s=2.5)
axes[0].set_ylabel("brillo", fontsize=7.5)
fig.supxlabel("fase (dos ciclos)", fontsize=7.5, y=0.02)
fig.tight_layout(w_pad=0.6)
guardar(fig, "clases_curvas.png")

# ---------------------------------------------------------------- preprocesamiento: nuestro vs repositorio
comp = pd.read_csv(raiz / "resultados/estrategias_probadas/preprocesamiento_alerce/comparacion_auroc.csv", header=[0, 1],
                   index_col=0)
clus = pd.read_csv(raiz / "resultados/estrategias_probadas/preprocesamiento_alerce/clustering_mismas_estrellas.csv",
                   index_col=0)
metricas_pre = {
    "AUROC\nMCDSVDD": (comp.loc["prom", ("actual_filtradas", "mcdsvdd")], comp.loc["prom", ("alerce", "mcdsvdd")]),
    "ARI\nMCDSVDD": (clus.loc["MCDSVDD (actual)", "ari"], clus.loc["MCDSVDD (alerce)", "ari"]),
    "ARI\nGMM": (clus.loc["GMM (actual)", "ari"], clus.loc["GMM (alerce)", "ari"]),
}
print("preprocesamiento:", metricas_pre)
conj_alerce, _, _ = preparar_conjuntos(X, labels, oids, solo_periodo_color=False, metodo="alerce")
xa = conj_alerce["x_train"]
# x' = tanh((x - min) / (max - min) - 0.5): dentro del rango fijo de la tabla queda en (-0.46, 0.46); lo que cae
# fuera lo comprime la tanh. Los NaN valen -1.1.
valido = np.abs(xa + 1.1) > 1e-6
fuera = ((np.abs(xa) > np.tanh(0.5) + 1e-6) & valido).sum(axis=0) / np.maximum(valido.sum(axis=0), 1)
orden = np.sort(fuera)[::-1]
n_mitad = int((fuera > 0.5).sum())
print("features del repositorio:", xa.shape[1], "| fuera de rango en mas de la mitad de las estrellas:", n_mitad)

fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.35), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]
pos = np.arange(len(metricas_pre))
nuestro = [v[0] for v in metricas_pre.values()]
repo = [v[1] for v in metricas_pre.values()]
ax.bar(pos - 0.19, nuestro, 0.36, color=AZUL, label="nuestro")
ax.bar(pos + 0.19, repo, 0.36, color="#c9a227", label="repositorio del paper")
for x, v in zip(pos - 0.19, nuestro):
    ax.text(x, v + 0.015, coma(v), ha="center", fontsize=6.8)
for x, v in zip(pos + 0.19, repo):
    ax.text(x, v + 0.015, coma(v), ha="center", fontsize=6.8)
ax.set_xticks(pos, list(metricas_pre))
ax.set_ylim(0, 1.22)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_title("Mismas estrellas, distinto preprocesamiento")
ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=6.8)
ax = axes[1]
ax.bar(np.arange(len(orden)), orden, width=1.0, color=np.where(orden > 0.5, "#c0392b", "#c9a227"), linewidth=0)
ax.axhline(0.5, color="#555555", ls="--", lw=0.8)
ax.set_xlabel(f"las {len(orden)} features del repositorio, ordenadas")
ax.set_ylabel("estrellas fuera del rango")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_title("Repositorio: valores fuera de su rango fijo")
ax.text(n_mitad + 4, 0.78, f"{n_mitad} features con más de la mitad\nde las estrellas fuera del rango:\nla tanh las comprime",
        fontsize=6.8, color="#c0392b", va="center")
fig.tight_layout(w_pad=2.0)
guardar(fig, "preprocesamiento.png")

# ---------------------------------------------------------------- resultados del protocolo, con guía de lectura
protocolo = pd.read_csv(raiz / "resultados/principal/protocolo_por_fold.csv")
resumen = resumir_protocolo(protocolo)
print(resumen.round(3))
modelos = {"MCDSVDD": ("mcdsvdd", "o"), "GMM": ("gmm", "s"), "DAGMM": ("dagmm", "D"), "Autoencoder": ("ae", "^")}
filas = list(resumen.index) + ["Promedio"]

# paneles pequeños: uno por clase escondida y el promedio; una barra horizontal por modelo con su valor
fig, axes = plt.subplots(2, 3, figsize=(6.9, 3.15), sharex=True)
nombres_mod = list(modelos)
yy = np.arange(len(nombres_mod))[::-1]
for ax, fila in zip(axes.ravel(), filas):
    for y, nombre in zip(yy, nombres_mod):
        col = modelos[nombre][0]
        v = resumen[col].mean() if fila == "Promedio" else resumen.loc[fila, col]
        ax.barh(y, v - 0.3, left=0.3, height=0.68, color=COL_MODELO[nombre])
        ax.text(v + 0.01, y, coma(v), va="center", fontsize=6.6, color=COL_MODELO[nombre], fontweight="bold")
    p = resumen["paper_mcdsvdd"].mean() if fila == "Promedio" else resumen.loc[fila, "paper_mcdsvdd"]
    ax.plot([p, p], [yy[0] - 0.42, yy[0] + 0.42], color="black", lw=1.6, zorder=4)
    ax.axvline(0.5, color="black", ls=":", lw=0.8)
    ax.set_title("Promedio de las 5" if fila == "Promedio" else f"Se esconde {fila}", fontsize=8.5,
                 fontweight="bold" if fila == "Promedio" else "normal")
    ax.set_xlim(0.3, 1.08)
    ax.set_xticks([0.5, 0.75, 1.0], ["0,5", "0,75", "1"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
for ax in axes[1]:
    ax.set_xlabel("AUROC", fontsize=7.5)
manijas = [plt.Rectangle((0, 0), 1, 1, color=COL_MODELO[n], label=n) for n in nombres_mod]
manijas += [plt.Line2D([], [], color="black", lw=1.6, label="MCDSVDD del paper"),
            plt.Line2D([], [], color="black", ls=":", lw=0.8, label="azar (0,5)")]
fig.legend(handles=manijas, loc="upper center", ncol=6, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.06),
           handlelength=1.3, columnspacing=1.0)
fig.tight_layout(h_pad=1.0, w_pad=1.2)
guardar(fig, "auroc_resultados.png")

# guía para leer el AUROC (anexo): tres curvas ROC simuladas, en grises, con leyenda
fig, ax = plt.subplots(figsize=(3.0, 2.6))
rng = np.random.default_rng(3)
normales = rng.normal(0, 1, 2000)
for media, color, texto in ((3.2, "#111111", "separa casi perfecto"), (1.2, "#777777", "separa a medias"),
                            (0.0, "#bbbbbb", "como el azar")):
    a = rng.normal(media, 1, 220)
    yv, sv = np.r_[np.zeros(len(normales)), np.ones(len(a))], np.r_[normales, a]
    fpr, tpr, _ = roc_curve(yv, sv)
    ax.plot(fpr, tpr, color=color, lw=2.0, label=f"{coma(roc_auc_score(yv, sv))}: {texto}")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.01)
ax.set_aspect("equal")
ax.set_xlabel("normales marcadas como raras", fontsize=7)
ax.set_ylabel("escondidas detectadas", fontsize=7)
ax.tick_params(labelsize=6.5)
ax.legend(title="AUROC", title_fontsize=6.5, fontsize=6.2, frameon=True, framealpha=0.95, edgecolor="#dddddd",
          loc="lower right", handlelength=1.4)
ax.set_title("Cómo leer el AUROC (ejemplo simulado)", fontsize=8.5)
fig.tight_layout()
guardar(fig, "auroc_guia.png")

# ---------------------------------------------------------------- latentes de test: por qué MCDSVDD
emb_30 = umap_2d(z_test_30)
emb_dagmm = umap_2d(salida_dagmm["z"])
emb_mcd = umap_2d(z_mcd, vecinos=15)
fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.3))
for ax, emb, titulo in ((axes[0], emb_30, "Autoencoder (espacio del GMM)"), (axes[1], emb_dagmm, "DAGMM"),
                        (axes[2], emb_mcd, "MCDSVDD")):
    puntos_por_clase(ax, emb, y_te, s=3.5)
    ax.set_title(titulo)
leyenda_clases(fig, y=-0.07)
fig.tight_layout(w_pad=1.2)
guardar(fig, "latentes.png")

# ---------------------------------------------------------------- grupos que forma cada modelo
fig, axes = plt.subplots(2, 3, figsize=(6.9, 3.15), gridspec_kw={"height_ratios": [1.3, 1]})
for j, (nombre, emb, pred, etiqueta) in enumerate((
        ("GMM", emb_30, pred_gmm, lambda g: f"grupo {g}"),
        ("DAGMM", emb_dagmm, pred_dagmm, lambda g: f"grupo {g}"),
        ("MCDSVDD", emb_mcd, pred_mcd, lambda g: f"centro {g}"))):
    puntos_por_clase(axes[0, j], emb, y_te, s=3)
    axes[0, j].set_title(f"{nombre}: ARI {coma(ari[nombre])}", fontsize=9)
    ax = axes[1, j]
    tabla = pd.crosstab(pred, y_te).reindex(columns=clases, fill_value=0)
    frac = tabla.div(tabla.sum(axis=1), axis=0)
    yy = np.arange(len(tabla))[::-1]
    izq = np.zeros(len(tabla))
    for c in clases:
        ax.barh(yy, frac[c], left=izq, color=COLORES[c], height=0.72, linewidth=0)
        izq += frac[c].to_numpy()
    for y, n in zip(yy, tabla.sum(axis=1)):
        ax.text(1.02, y, str(n), va="center", fontsize=6.3, color="#555555")
    ax.set_yticks(yy, [etiqueta(g) for g in tabla.index], fontsize=6.8)
    ax.set_xticks([0, 0.5, 1], ["0 %", "50 %", "100 %"], fontsize=6.5)
    ax.set_xlim(0, 1.13)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("clases dentro de cada grupo", fontsize=7)
leyenda_clases(fig, y=-0.04)
fig.tight_layout(h_pad=1.2, w_pad=1.0)
guardar(fig, "grupos_modelos.png")

# ---------------------------------------------------------------- grupos vs clases (anexo)
fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.15), gridspec_kw={"width_ratios": [5, 2.6, 5]})
mapa_calor(axes[0], pd.crosstab(y_te, pred_gmm), f"GMM: ARI {coma(ari['GMM'])}", "componente")
mapa_calor(axes[1], pd.crosstab(y_te, pred_dagmm), f"DAGMM: ARI {coma(ari['DAGMM'])}", "componente")
mapa_calor(axes[2], pd.crosstab(y_te, pred_mcd), f"MCDSVDD: ARI {coma(ari['MCDSVDD'])}", "centro")
axes[1].set_yticks([])
axes[2].set_yticks([])
fig.tight_layout(w_pad=1.0)
guardar(fig, "clusters_clases.png")

# ---------------------------------------------------------------- puntajes de todas las estrellas
puntajes = pd.read_csv(raiz / "resultados/principal/puntajes_validacion_cruzada.csv")
frec = 1 / X["Multiband_period_g_r"]
info = pd.DataFrame({"oid": oids, "calidad_ok": np.asarray(filtro_detecciones(X), dtype=bool),
                     "periodo_alias": ((frec.round() >= 1) & ((frec - frec.round()).abs() < 0.01)).to_numpy()})
puntajes = puntajes.merge(info, on="oid", validate="one_to_one")
for d, asignada in (("mcd", "mcd_centro"), ("gmm", "gmm_clase_componente")):
    puntajes[f"{d}_categoria"] = categorizar(puntajes[f"{d}_anomalia"], puntajes["clase"], puntajes[asignada],
                                             calidad_ok=puntajes["calidad_ok"],
                                             periodo_alias=puntajes["periodo_alias"])
anom = puntajes[puntajes["mcd_anomalia"]]
print("anomalias MCDSVDD:", len(anom), anom["mcd_categoria"].value_counts().to_dict())

fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.35), gridspec_kw={"width_ratios": [1.2, 1]})
ax = axes[0]
razon = puntajes["mcd_razon"].to_numpy()
bordes = np.linspace(0, max(1.6, np.quantile(razon, 0.9995)), 80)
ax.hist(np.clip(razon, 0, bordes[-1]), bins=bordes, color="#9fb3d9", linewidth=0)
ax.hist(np.clip(razon[razon > 1], 0, bordes[-1]), bins=bordes, color="#c0392b", linewidth=0)
ax.axvline(1, color="black", ls="--", lw=1)
ax.set_yscale("log")
ax.set_xlabel("puntaje = distancia al centro / umbral")
ax.set_ylabel("estrellas")
ax.text(1.03, ax.get_ylim()[1] * 0.3, f"umbral\n{len(anom)} anomalías\n({coma(100 * len(anom) / len(puntajes), 1)} %)",
        fontsize=7, color="#c0392b", va="top")
ax.set_title(f"Las {miles(len(puntajes))} estrellas, cada una con un modelo que no la vio")
ax = axes[1]
tabla_cat = pd.crosstab(anom["clase"], anom["mcd_categoria"]).reindex(index=clases, columns=list(COL_CATEGORIA),
                                                                      fill_value=0)
izq = np.zeros(len(clases))
for cat, color in COL_CATEGORIA.items():
    ax.barh(clases, tabla_cat[cat], left=izq, color=color, label=f"{cat} ({tabla_cat[cat].sum()})", height=0.65)
    izq += tabla_cat[cat].to_numpy()
ax.invert_yaxis()
ax.set_xlabel("anomalías de MCDSVDD")
ax.legend(frameon=False, loc="upper right", fontsize=6.8)
ax.set_title("¿Qué tipo de anomalía es?")
fig.tight_layout(w_pad=2.0)
guardar(fig, "puntajes.png")

# ---------------------------------------------------------------- candidatos vs errores de datos
elegidos_cand, elegidos_err = ELEGIDOS_CAND, ELEGIDOS_ERR
ficha = puntajes.set_index("oid")
for banda in ("g", "r"):
    ficha[f"det_{banda}"] = X.set_index(oids).loc[ficha.index, f"n_det_{banda}"].fillna(0).astype(int)
fig, axes = plt.subplots(2, 4, figsize=(6.9, 3.05))
for j, o in enumerate(elegidos_cand):
    f = ficha.loc[o]
    assert f["mcd_categoria"] == CANDIDATO, o
    otros = [n for n, d in (("GMM", "gmm"), ("DAGMM", "dagmm")) if f[f"{d}_anomalia"]]
    extra = f" · {' y '.join(otros)} también" if otros else ""
    titulo = f"{f['clase']} · {per(periodo_de[o])}\n{f['mcd_semillas']}/5 semillas{extra}"
    curva(axes[0, j], o, titulo, s=3)
for j, o in enumerate(elegidos_err):
    f = ficha.loc[o]
    assert f["mcd_categoria"] == ERROR_DATOS, o
    if f["det_g"] < 6 or f["det_r"] < 6:
        motivo = f"{f['det_g']} obs. en g y {f['det_r']} en r (mín. 6)"
    else:
        motivo = "período en alias de 1 día"
    curva(axes[1, j], o, f"{f['clase']} · {per(periodo_de[o])}\n{motivo}", s=3)
axes[0, 0].set_ylabel("candidatos", fontsize=9, fontweight="bold", color="#b8860b")
axes[1, 0].set_ylabel("errores de datos", fontsize=9, fontweight="bold", color="#555555")
fig.supxlabel("fase (dos ciclos) · verde = banda g, rojo = banda r, cada una centrada en su mediana", fontsize=7.5,
              y=0.01)
fig.tight_layout(w_pad=0.6, h_pad=0.9)
guardar(fig, "candidatos_vs_errores.png")
print("ejemplos:", ficha.loc[elegidos_cand + elegidos_err, ["clase", "mcd_categoria", "mcd_semillas", "det_g", "det_r"]])

# ---------------------------------------------------------------- dónde quedan las anomalías
orden_s = ("train", "val", "test")
oids_todas = np.concatenate([conjuntos[f"oid_{s}"].to_numpy() for s in orden_s])
x_todas = np.concatenate([conjuntos[f"x_{s}"] for s in orden_s])
x30_todas = np.concatenate([conjuntos_30[f"x_{s}"] for s in orden_s])
clase_todas = np.concatenate([conjuntos[f"y_{s}"].to_numpy() for s in orden_s])
reductor_mcd = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42).fit(latente(mcd, x_todas))
emb_mcd_todas = reductor_mcd.embedding_
centros_emb = reductor_mcd.transform(centros)  # los 5 centros de MCDSVDD en el mismo UMAP
emb30_todas = umap_2d(latente(ae_30, x30_todas))
pos_de = pd.Series(np.arange(len(oids_todas)), index=oids_todas)
marcadores = {CANDIDATO: ("*", 70, COL_CATEGORIA[CANDIDATO]), OTRA_CLASE: ("^", 22, COL_CATEGORIA[OTRA_CLASE]),
              ERROR_DATOS: ("X", 22, "#222222")}
fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.05))
for ax, emb, d, titulo in ((axes[0], emb_mcd_todas, "mcd", "MCDSVDD: latente de MCDSVDD"),
                           (axes[1], emb30_todas, "gmm", "GMM: latente del autoencoder de 30 features")):
    puntos_por_clase(ax, emb, clase_todas, s=2.5, alpha=0.25)
    a = puntajes[puntajes[f"{d}_anomalia"]]
    for cat, (m, s, color) in marcadores.items():
        filas = pos_de[a.loc[a[f"{d}_categoria"] == cat, "oid"]].to_numpy()
        ax.scatter(emb[filas, 0], emb[filas, 1], marker=m, s=s, c=color, edgecolors="black", linewidths=0.4,
                   zorder=3)
    ax.set_title(f"{titulo} ({len(a)} anomalías)", fontsize=8.5)
extra = [plt.Line2D([], [], marker=m, ls="", ms=6 if cat == CANDIDATO else 4.5, color=color, markeredgecolor="black",
                    markeredgewidth=0.4, label=cat) for cat, (m, _, color) in marcadores.items()]
leyenda_clases(fig, y=-0.06, extra=extra)
fig.tight_layout(w_pad=1.0)
guardar(fig, "ubicacion_anomalias.png")

# ---------------------------------------------------------------- ejemplos: típica, candidato y error por clase
fig, axes = plt.subplots(3, 5, figsize=(6.9, 3.75))
for j, c in enumerate(clases):
    cand_o, err_o = EJEMPLOS[c]
    assert ficha.loc[cand_o, "mcd_categoria"] == CANDIDATO and ficha.loc[cand_o, "clase"] == c, cand_o
    assert ficha.loc[err_o, "mcd_categoria"] == ERROR_DATOS and ficha.loc[err_o, "clase"] == c, err_o
    o = prototipo[c]
    curva(axes[0, j], o, f"{c}\n{per(periodo_de[o])}", s=2.2, borde=AZUL)
    curva(axes[1, j], cand_o, per(periodo_de[cand_o]), s=2.2, borde="#d4a017")
    f = ficha.loc[err_o]
    motivo = f"{f['det_g']} obs. en g, {f['det_r']} en r" if (f["det_g"] < 6 or f["det_r"] < 6) else "alias de 1 día"
    curva(axes[2, j], err_o, f"{per(periodo_de[err_o])}\n{motivo}", s=2.2, borde="#555555")
axes[0, 0].set_ylabel("típica", fontsize=8.5, fontweight="bold", color=AZUL)
axes[1, 0].set_ylabel("candidato", fontsize=8.5, fontweight="bold", color="#9a7400")
axes[2, 0].set_ylabel("error de datos", fontsize=8.5, fontweight="bold", color="#333333")
fig.supxlabel("fase (dos ciclos) · verde = banda g, rojo = banda r", fontsize=7, y=0.01)
fig.tight_layout(w_pad=0.5, h_pad=0.6)
guardar(fig, "ejemplos_curvas.png")

# ---------------------------------------------------------------- dónde quedan las anomalías de una clase (EB),
# con todos los grupos a la vista
CASO_CANDIDATO, CASO_ERROR = EJEMPLOS["EB"]
anom_eb = puntajes[puntajes["mcd_anomalia"] & (puntajes["clase"] == "EB")]
fig, ax = plt.subplots(figsize=(6.9, 3.5))
puntos_por_clase(ax, emb_mcd_todas, clase_todas, s=3, alpha=0.22)
for cat, (m, s, color) in marcadores.items():
    filas = pos_de[anom_eb.loc[anom_eb["mcd_categoria"] == cat, "oid"]].to_numpy()
    ax.scatter(emb_mcd_todas[filas, 0], emb_mcd_todas[filas, 1], marker=m, s=s * 1.4, c=color, edgecolors="black",
               linewidths=0.5, zorder=3)
for k, c in enumerate(clases):
    ax.scatter(*centros_emb[k], marker="P", s=120, c=COLORES[c], edgecolors="black", linewidths=1.1, zorder=4)
    ax.annotate(f"centro {c}", centros_emb[k], xytext=(6, -10), textcoords="offset points", fontsize=7,
                fontweight="bold")
for o, texto, color, desplazamiento in ((prototipo["EB"], "típica EB", AZUL, (55, -8)),
                                        (CASO_CANDIDATO, "candidato (268 d)", "#9a7400", (-95, -22)),
                                        (CASO_ERROR, "error (alias 1 d)", "#333333", (-95, 22))):
    x0, y0 = emb_mcd_todas[pos_de[o]]
    ax.scatter(x0, y0, s=55, facecolors="none", edgecolors=color, linewidths=1.4, zorder=5)
    ax.annotate(texto, (x0, y0), xytext=desplazamiento, textcoords="offset points", fontsize=7, color=color,
                fontweight="bold", arrowprops={"arrowstyle": "-", "color": color, "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85})
ax.set_title(f"Latente de MCDSVDD, las {miles(len(clase_todas))} estrellas: anomalías de EB ({len(anom_eb)})",
             fontsize=8.5)
manijas = [plt.Line2D([], [], marker="o", ls="", ms=4.5, color=col, label=k) for k, col in COLORES.items()]
manijas += [plt.Line2D([], [], marker="P", ls="", ms=7, color="white", markeredgecolor="black", label="centro")]
manijas += [plt.Line2D([], [], marker=m, ls="", ms=6.5 if cat == CANDIDATO else 5, color=color,
                       markeredgecolor="black", markeredgewidth=0.5,
                       label=f"{cat} ({int((anom_eb['mcd_categoria'] == cat).sum())})")
            for cat, (m, _, color) in marcadores.items()]
ax.legend(handles=manijas, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
fig.tight_layout()
guardar(fig, "ubicacion_eb.png")
print("anomalias EB:", anom_eb["mcd_categoria"].value_counts().to_dict())

# ---------------------------------------------------------------- respaldo: estabilidad entre semillas
fig, ax = plt.subplots(figsize=(3.3, 1.9))
estab = anom["mcd_semillas"].value_counts().reindex(range(1, 6), fill_value=0)
ax.bar(estab.index, estab.values, color=[("#9fb3d9" if k < 4 else AZUL) for k in estab.index], width=0.7)
for k, v in estab.items():
    ax.text(k, v + 1, str(v), ha="center", fontsize=7)
ax.set_xlabel("semillas (de 5) en que supera el umbral")
ax.set_ylabel("anomalías")
ax.set_title("Estabilidad de las 138 anomalías de MCDSVDD", fontsize=8.5)
fig.tight_layout()
guardar(fig, "estabilidad.png")

# ---------------------------------------------------------------- respaldo: preprocesamiento
emb_crudo = umap_2d(X.fillna(X.median()))
emb_pre = umap_2d(np.vstack([conjuntos[f"x_{s}"] for s in orden_s]))
fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.55))
puntos_por_clase(axes[0], emb_crudo, labels.to_numpy(), s=2.5, alpha=0.45)
axes[0].set_title("Sin preprocesar (178 features)")
puntos_por_clase(axes[1], emb_pre, clase_todas, s=2.5, alpha=0.45)
axes[1].set_title("Con preprocesamiento (140)")
leyenda_clases(fig, y=-0.08)
fig.tight_layout(w_pad=1.5)
guardar(fig, "umap_features.png")

partes = particionar(X, labels, oids)
spec = especificar_transformaciones(partes["x_train"])
xt = aplicar_transformaciones_elemento(partes["x_train"], spec)
p01, p99 = xt.quantile(0.01), xt.quantile(0.99)
ejemplo = "Harmonics_mag_1_g"
v = xt[ejemplo].dropna()
fig, axes = plt.subplots(2, 1, figsize=(3.9, 3.6))
ax = axes[0]
logp = np.log10(partes["x_train"]["Multiband_period_g_r"].clip(lower=1e-8)).to_numpy()
y_tr_txt = partes["y_train"].to_numpy()
bordes = np.linspace(-1.7, 3.2, 70)
for clase, color in COLORES.items():
    ax.hist(logp[y_tr_txt == clase], bins=bordes, histtype="stepfilled", alpha=0.5, color=color, label=clase,
            linewidth=0)
ax.set_xticks([-1, 0, 1, 2, 3], ["0,1", "1", "10", "100", "1000"])
ax.set_xlabel("período multibanda (días)")
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_title("Período en escala logarítmica")
ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.02), columnspacing=0.6, handlelength=0.9,
          handletextpad=0.25, fontsize=6.5)
ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
ax = axes[1]
ax.hist(v, bins=70, color=AZUL, alpha=0.85)
ax.set_yscale("log")
lim = float(p99[ejemplo])
ax.axvline(lim, color="#d95f02", ls="--", lw=1.0)
ax.axvspan(lim, float(v.max()), color="#d95f02", alpha=0.12, lw=0)
ax.text(lim + 0.02 * float(v.max()), ax.get_ylim()[1] * 0.35, "sobre el percentil 99:\nse reemplaza por el límite",
        fontsize=6.5, color="#a04000", va="top")
ax.set_xlabel("amplitud del primer armónico, banda g, tras log(1+x)")
ax.set_ylabel("estrellas")
ax.set_title("Recorte de valores extremos")
fig.tight_layout(h_pad=1.0)
guardar(fig, "transformaciones.png")

# ---------------------------------------------------------------- respaldo: AUROC por clase con cada preprocesamiento
fig, ax = plt.subplots(figsize=(4.2, 2.0))
cl = ["CEP", "DSCT", "EB", "LPV", "RRL"]
pos = np.arange(len(cl))
a1 = comp.loc[cl, ("actual_filtradas", "mcdsvdd")].to_numpy()
a2 = comp.loc[cl, ("alerce", "mcdsvdd")].to_numpy()
ax.bar(pos - 0.19, a1, 0.36, color=AZUL, label="nuestro")
ax.bar(pos + 0.19, a2, 0.36, color="#c9a227", label="repositorio")
ax.set_xticks(pos, cl)
ax.set_xlabel("clase escondida")
ax.set_ylim(0.6, 0.95)
ax.set_ylabel("AUROC MCDSVDD")
ax.legend(frameon=False, ncol=2, fontsize=6.8, loc="upper left")
fig.tight_layout()
guardar(fig, "preprocesamiento_por_clase.png")
print("listo")
