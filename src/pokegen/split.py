"""Leakage-aware data splits.

Members of one evolution family share palette, silhouette and motifs, so a random split
lets the model "recognise the family" instead of estimating the generation. Every split
here keeps a family entirely on one side.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def family_kfold(
    df: pd.DataFrame, label: str, n_splits: int = 5, seed: int = 0
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Stratified (approximately) on `label`, grouped by `family_id`."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    yield from cv.split(df, df[label], groups=df["family_id"])


def temporal_split(df: pd.DataFrame, label: str, train_until: int) -> tuple[np.ndarray, np.ndarray]:
    """Train on generations <= train_until, test on the next one.

    Families that straddle the boundary (e.g. Pichu gen2 / Pikachu gen1) are removed from
    the training side so the test generation never leaks through a relative.
    """
    test_mask = df[label] == train_until + 1
    test_families = set(df.loc[test_mask, "family_id"])
    train_mask = (df[label] <= train_until) & ~df["family_id"].isin(test_families)
    return np.flatnonzero(train_mask), np.flatnonzero(test_mask)
