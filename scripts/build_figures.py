import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

from pokegen import analysis, provenance, report

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

p = Path("runs/dinov3-reproduction")
data = Path("data/raw")
out = p / "figures"
out.mkdir(exist_ok=True)
analysis.BACKBONE = "vit_base_patch16_dinov3.lvd1689m"
analysis.MAIN_FEATURES = p / "base.npz"
analysis.IMG_SIZE = 512
run_id = json.loads((p / "extraction-session.json").read_text())["run_id"]
with np.load(p / "base.npz", allow_pickle=True) as archive:
    provenance.validate(archive, data, {"run_id": run_id, "variant": "base"})
report.style()
report.confusion(p / "run-v3", out)
report.per_generation(p / "run-v3", out)
df, x, models, _ = analysis.oof_models(data)
saved = pd.read_csv(p / "run-v3/predictions.csv", dtype={"page_id": str}).set_index("page_id")
assert np.array_equal(saved.loc[df.page_id, "pred"], df.pred)
hand = np.load(p / "handcrafted.npz", allow_pickle=True)
provenance.validate(
    hand, data, {"backbone": "handcrafted", "pool": "handcrafted", "run_id": run_id}
)
h = pd.DataFrame(analysis.aligned_features(hand, df), columns=analysis.HANDCRAFTED_NAMES)
fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
stats = {}
for ax, key in zip(axes.flat, analysis.HANDCRAFTED_NAMES, strict=True):
    true = h[key].groupby(df.species_gen).mean().reindex(range(1, 10))
    pred = h[key].groupby(df.pred).mean().reindex(range(1, 10))
    rt = float(spearmanr(h[key], df.species_gen).statistic)
    rp = float(spearmanr(h[key], df.pred).statistic)
    stats[key] = {"rho_true": rt, "rho_pred": rp}
    ax.plot(
        range(1, 10),
        true,
        color=report.SERIES_1,
        marker="o",
        ms=4,
        label="本当の世代ごと",
    )
    ax.plot(
        range(1, 10),
        pred,
        color=report.SERIES_2,
        marker="o",
        ms=4,
        label="モデルの答えごと",
    )
    ax.set_title(analysis.STAT_LABELS[key], loc="left", fontsize=10)
    ax.text(
        0.02,
        0.97,
        f"順位相関  本当 {rt:+.2f} / 答え {rp:+.2f}",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
        color=report.TEXT_2,
    )
    ax.set_xticks(range(1, 10))
    ax.set_xlabel("世代")
handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper right", ncol=2)
fig.suptitle("わかりやすい画像の指標と世代の関係（平均値）", x=0.01, ha="left", weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(out / "stats.png", dpi=150, bbox_inches="tight")
plt.close(fig)
(out / "stats.json").write_text(json.dumps(stats, indent=2))
xy = TSNE(n_components=2, perplexity=30, random_state=0, init="pca").fit_transform(
    PCA(n_components=50, random_state=0).fit_transform(StandardScaler().fit_transform(x))
)
fig, axes = plt.subplots(3, 3, figsize=(10, 10), sharex=True, sharey=True)
y = df.species_gen.to_numpy()
for ax, gen in zip(axes.flat, range(1, 10), strict=True):
    ax.scatter(xy[y != gen, 0], xy[y != gen, 1], s=6, color="#d9d8d3", linewidth=0)
    ax.scatter(
        xy[y == gen, 0],
        xy[y == gen, 1],
        s=12,
        color=report.SERIES_1,
        edgecolor=report.SURFACE,
        linewidth=0.5,
    )
    ax.set_title(f"{gen}世代（{(y == gen).sum()}匹）", loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
fig.suptitle("DINOv3 特徴空間の地図（PCA → t-SNE）", x=0.01, ha="left", weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(out / "tsne.png", dpi=140, bbox_inches="tight")
plt.close(fig)
analysis.run_patchmap(data, out, "mps" if torch.backends.mps.is_available() else "cpu", 2)
if (p / "finetune256/metrics.json").exists():
    report.learning_curves(p / "finetune256", out)
print("figures complete", flush=True)
