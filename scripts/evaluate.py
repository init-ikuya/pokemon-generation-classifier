import json
from pathlib import Path

import numpy as np

from pokegen import analysis, provenance, report
from pokegen.ordinal import ordinal_metrics
from pokegen.probe import fit_predict, load
from pokegen.split import family_kfold

p = Path("runs/dinov3-reproduction")
data = Path("data/raw")
all_results = {}
run_id = json.loads((p / "extraction-session.json").read_text())["run_id"]
weights = {}
labels = {key: label for key, label, _ in analysis.VARIANTS}
for key in [
    "base",
    "original_frame",
    "grayscale",
    "silhouette",
    "blur",
    "lineart",
    "handcrafted",
    "vit256",
    "convnext224",
    "convnext512",
    "cls",
]:
    path = p / ("base.npz" if key == "cls" else key + ".npz")
    if not path.exists():
        raise FileNotFoundError(f"Missing features: {path}")
    actual_key = "base" if key == "cls" else key
    backbone = (
        "handcrafted"
        if key == "handcrafted"
        else (
            "convnext_base.dinov3_lvd1689m"
            if key.startswith("convnext")
            else "vit_base_patch16_dinov3.lvd1689m"
        )
    )
    size = 256 if key in ("vit256", "handcrafted") else (224 if key == "convnext224" else 512)
    pool = (
        "handcrafted"
        if key == "handcrafted"
        else ("default" if key.startswith("convnext") else "clsmean")
    )
    with np.load(path, allow_pickle=True) as archive:
        meta = provenance.validate(
            archive,
            data,
            {
                "run_id": run_id,
                "variant": actual_key,
                "backbone": backbone,
                "img_size": size,
                "pool": pool,
            },
        )
    if backbone != "handcrafted":
        weights.setdefault(backbone, meta["weights_sha256"])
        if meta["weights_sha256"] != weights[backbone]:
            raise ValueError(f"pretrained weights differ between {backbone} features")
    df, x = load(data, path, "species_gen", True)
    if key == "cls":
        x = x[:, : x.shape[1] // 2]
    y = df.species_gen.to_numpy()
    groups = df.family_id.to_numpy()
    seeds = []
    selected = []
    for seed in range(5):
        pred = np.empty_like(y)
        folds = np.full(len(y), -1)
        foldmetrics = {}
        for fold, (tr, te) in enumerate(family_kfold(df, "species_gen", seed=seed)):
            pred[te], c = fit_predict(x[tr], y[tr], x[te], groups[tr], None)
            selected.append(c)
            if seed == 0:
                folds[te] = fold
                foldmetrics[fold] = ordinal_metrics(y[te], pred[te])
        seeds.append(ordinal_metrics(y, pred))
        if seed == 0 and key == "base":
            run = p / "run-v3"
            run.mkdir(exist_ok=True)
            df.assign(pred=pred, fold=folds)[
                [
                    "page_id",
                    "name",
                    "subname",
                    "family_id",
                    "species_gen",
                    "pred",
                    "fold",
                    "image_path",
                ]
            ].to_csv(run / "predictions.csv", index=False)
            (run / "config.json").write_text(json.dumps({"label": "species_gen", "kind": "probe"}))
            (run / "metrics.json").write_text(
                json.dumps({"folds": foldmetrics, "pooled": seeds[0]}, default=float)
            )
    all_results[key] = {
        "seeds": seeds,
        "mean": {k: float(np.mean([v[k] for v in seeds])) for k in seeds[0]},
        "chosen_C": selected,
    }
    (p / "evaluation.json").write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False, default=float)
    )
    print(key, all_results[key]["mean"], flush=True)
if all(
    k in all_results
    for k in ["base", "original_frame", "grayscale", "silhouette", "blur", "lineart"]
):
    report.style()
    report.comparison(
        {
            labels[k]: all_results[k]["seeds"]
            for k in [
                "base",
                "original_frame",
                "grayscale",
                "silhouette",
                "blur",
                "lineart",
            ]
        },
        p / "ablation.png",
        float(df.species_gen.value_counts(normalize=True).max()),
    )

report.comparison(
    {
        "Handcrafted + logistic regression": all_results["handcrafted"]["seeds"],
        "DINOv3-B ViT + logistic regression": all_results["base"]["seeds"],
        "DINOv3 ConvNeXt-B + logistic regression": all_results["convnext512"]["seeds"],
    },
    p / "model-comparison.png",
    float(df.species_gen.value_counts(normalize=True).max()),
)
