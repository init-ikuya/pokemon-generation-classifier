"""Identify feature inputs so incompatible runs cannot silently be combined."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import PIL
import sklearn
import timm
import torch
import torchvision

VERSION = 1


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def data_signature(data: Path, ids) -> dict:
    df = pd.read_csv(data / "dataset.csv", dtype={"page_id": str})
    if df.page_id.duplicated().any():
        raise ValueError("duplicate page IDs in dataset")
    paths = df.set_index("page_id").image_path.to_dict()
    ids = [str(i) for i in ids]
    if len(ids) != len(set(ids)) or not set(ids).issubset(paths):
        raise ValueError("feature IDs missing or duplicated in dataset")
    digest = hashlib.sha256()
    for pid in sorted(ids):
        digest.update(
            json.dumps([pid, paths[pid], file_hash(data / paths[pid])], ensure_ascii=False).encode()
        )
    return {"dataset_sha256": file_hash(data / "dataset.csv"), "images_sha256": digest.hexdigest()}


def code_signature() -> dict:
    root = Path(__file__).parent
    return {
        name: file_hash(root / name) for name in ("features.py", "analysis.py", "provenance.py")
    }


def environment() -> dict:
    return {
        "timm": timm.__version__,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "scikit_learn": sklearn.__version__,
        "pillow": PIL.__version__,
        "numpy": np.__version__,
    }


def model_hash(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def array_hash(x) -> str:
    array = np.ascontiguousarray(x)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def metadata(
    data: Path,
    ids,
    *,
    variant: str,
    backbone: str,
    img_size: int | None,
    pool: str,
    weights: str | None = None,
    run_id: str | None = None,
) -> dict:
    return {
        "version": VERSION,
        "data": data_signature(data, ids),
        "code": code_signature(),
        "environment": environment(),
        "variant": variant,
        "backbone": backbone,
        "img_size": img_size,
        "pool": pool,
        "weights_sha256": weights,
        "run_id": run_id,
    }


def save_features(path: Path, ids, x, meta: dict, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {**meta, "features_sha256": array_hash(x)}
    # Rename a fully written file to avoid a partly written archive on interruption.
    fd, temp = tempfile.mkstemp(dir=path.parent, suffix=".npz")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(
                f,
                page_id=np.asarray(ids, dtype=str),
                x=x,
                metadata=json.dumps(meta, sort_keys=True),
                **extra,
            )
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def validate(npz, data: Path, expected: dict | None = None) -> dict:
    if "metadata" not in npz:
        raise ValueError("feature provenance missing; regenerate features")
    try:
        meta = json.loads(str(npz["metadata"].item()))
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError("invalid feature provenance; regenerate features") from exc
    if meta.get("version") != VERSION:
        raise ValueError("unknown feature provenance version; regenerate features")
    if meta.get("backbone") != "handcrafted" and not meta.get("weights_sha256"):
        raise ValueError("feature model weight hash missing; regenerate features")
    checks = {
        "data": data_signature(data, npz["page_id"]),
        "code": code_signature(),
        "environment": environment(),
        "features_sha256": array_hash(npz["x"]),
    }
    checks.update(expected or {})
    for key, value in checks.items():
        if meta.get(key) != value:
            raise ValueError(f"feature provenance mismatch ({key}); regenerate features")
    return meta
