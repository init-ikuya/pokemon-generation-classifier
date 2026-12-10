"""Torch dataset over data/raw/dataset.csv."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from pokegen.features import load_rgb


def load_table(data: Path, label: str, include_forms: bool) -> pd.DataFrame:
    """Rows usable for `label`: base forms only by default, undecided labels dropped."""
    df = pd.read_csv(data / "dataset.csv", dtype={"page_id": str})
    if not include_forms:
        df = df[df["form_index"] == 0]
    df = df.dropna(subset=[label]).reset_index(drop=True)
    df[label] = df[label].astype(int)
    return df


class PokemonImages(Dataset):
    """Yields (image tensor, 0-indexed generation)."""

    def __init__(
        self, df: pd.DataFrame, root: Path, label: str, transform: Callable, reframed: bool = True
    ):
        self.paths = [root / p for p in df["image_path"]]
        self.reframed = reframed
        self.targets = torch.tensor(df[label].to_numpy() - 1)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.transform(load_rgb(self.paths[i], self.reframed)), self.targets[i]
