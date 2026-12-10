import json
from pathlib import Path

import torch

from pokegen import provenance
from pokegen.dataset import load_table
from pokegen.features import embed

p = Path("data/raw")
d = load_table(p, "species_gen", False)
device = "mps" if torch.backends.mps.is_available() else "cpu"
Path("runs/dinov3-reproduction").mkdir(parents=True, exist_ok=True)
run_id = json.loads(Path("runs/dinov3-reproduction/extraction-session.json").read_text())["run_id"]
info = {}
x = embed(
    [p / f for f in d.image_path],
    "convnext_base.dinov3_lvd1689m",
    device,
    8,
    img_size=224,
    model_info=info,
)["default"]
meta = provenance.metadata(
    p,
    d.page_id,
    variant="convnext224",
    backbone="convnext_base.dinov3_lvd1689m",
    img_size=224,
    pool="default",
    weights=info["weights_sha256"],
    run_id=run_id,
)
meta["resolved_data_config"] = info["resolved_data_config"]
provenance.save_features(Path("runs/dinov3-reproduction/convnext224.npz"), d.page_id, x, meta)
