"""Selección / ranking de features con Random Forest (solo train)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def importancia_random_forest(
    x_train: np.ndarray,
    y_train: np.ndarray,
    nombres: list[str],
    semilla: int = 42,
    n_estimadores: int = 200,
) -> pd.DataFrame:
    clf = RandomForestClassifier(
        n_estimators=n_estimadores,
        max_depth=16,
        class_weight="balanced",
        random_state=semilla,
        n_jobs=-1,
    )
    clf.fit(x_train, y_train)
    tabla = pd.DataFrame({"feature": nombres, "importancia": clf.feature_importances_}).sort_values(
        "importancia", ascending=False
    )
    return tabla.reset_index(drop=True)


def ranking_balanceado(
    x_train: pd.DataFrame, y_train: np.ndarray, n: int = 30, semilla: int = 42
) -> list[str]:
    """Las `n` features más importantes (Gini) de un random forest balanceado, como el ranking de
    la Tabla 5 de Sánchez-Sáez et al. (2021): 500 árboles de profundidad máxima, sqrt(features)
    por división y valores faltantes = -999. Su BRF (imbalanced-learn) submuestrea las clases
    mayoritarias en cada árbol; aquí se usa class_weight="balanced_subsample" de scikit-learn.

    `x_train` son las features crudas de train (las columnas son las candidatas)."""
    clf = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=semilla,
        n_jobs=-1,
    )
    clf.fit(x_train.fillna(-999), np.asarray(y_train))
    importancia = pd.Series(clf.feature_importances_, index=x_train.columns)
    return list(importancia.sort_values(ascending=False).index[:n])
