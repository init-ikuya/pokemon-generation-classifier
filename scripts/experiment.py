import json
import uuid
from pathlib import Path

import numpy as np
import torch

from pokegen import analysis, provenance
from pokegen.dataset import load_table
from pokegen.features import embed, handcrafted

root = Path(".")
data = root / "data/raw"
out = Path("runs/dinov3-reproduction")
out.mkdir(parents=True, exist_ok=True)
run_id = uuid.uuid4().hex
(out / "extraction-session.json").write_text(json.dumps({"run_id": run_id}))
df = load_table(data, "species_gen", False)
paths = [data / p for p in df.image_path]
ids = df.page_id.to_numpy()
print("device", "mps" if torch.backends.mps.is_available() else "cpu", flush=True)
device = "mps" if torch.backends.mps.is_available() else "cpu"
name = "vit_base_patch16_dinov3.lvd1689m"
for key, _label, loader in analysis.VARIANTS:
    if key == "shuffle":
        continue
    print("extract", key, flush=True)
    info = {}
    result = embed(paths, name, device, 8, loader or analysis.load_rgb, 512, info)
    meta = provenance.metadata(
        data,
        ids,
        variant=key,
        backbone=name,
        img_size=512,
        pool="clsmean",
        weights=info["weights_sha256"],
        run_id=run_id,
    )
    meta["resolved_data_config"] = info["resolved_data_config"]
    provenance.save_features(out / (key + ".npz"), ids, result["clsmean"], meta)
print("extract handcrafted", flush=True)
meta = provenance.metadata(
    data,
    ids,
    variant="handcrafted",
    backbone="handcrafted",
    img_size=256,
    pool="handcrafted",
    run_id=run_id,
)
provenance.save_features(
    out / "handcrafted.npz", ids, np.stack([handcrafted(p) for p in paths]), meta
)
for backbone, size, key in [
    (name, 256, "vit256"),
    ("convnext_base.dinov3_lvd1689m", 512, "convnext512"),
]:
    print("extract", key, flush=True)
    info = {}
    result = embed(paths, backbone, device, 8, img_size=size, model_info=info)
    pool = "clsmean" if key == "vit256" else "default"
    meta = provenance.metadata(
        data,
        ids,
        variant=key,
        backbone=backbone,
        img_size=size,
        pool=pool,
        weights=info["weights_sha256"],
        run_id=run_id,
    )
    meta["resolved_data_config"] = info["resolved_data_config"]
    provenance.save_features(out / (key + ".npz"), ids, result[pool], meta)
print("extraction complete", flush=True)
