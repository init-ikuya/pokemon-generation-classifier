"""What does the main model look at? Four analyses of the frozen DINOv2 + linear probe.

    uv run pokegen-analysis ablation   # remove one kind of information, re-train, re-score
    uv run pokegen-analysis patchmap   # exact per-patch contribution maps
    uv run pokegen-analysis typical    # most typical images per generation + t-SNE map
    uv run pokegen-analysis stats      # human-readable image statistics vs generation

Everything lands in runs/analysis/ (git-ignored; contains artwork-derived images).
Run outside the macOS sandbox: the nested C search uses joblib multiprocessing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image, ImageFilter
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pokegen import provenance, report
from pokegen.dataset import load_table
from pokegen.features import HANDCRAFTED_NAMES, embed, load_rgb, load_rgba
from pokegen.labels import NUM_GENERATIONS
from pokegen.ordinal import ordinal_metrics
from pokegen.probe import C_GRID, fit_predict
from pokegen.split import family_kfold

BACKBONE = "vit_base_patch14_dinov2.lvd142m"
MAIN_FEATURES = Path("data/features") / f"{BACKBONE}__reframed__clsmean.npz"
IMG_SIZE = None
BATCH_SIZE = 8
LABEL = "species_gen"
GENS = np.arange(1, NUM_GENERATIONS + 1)


# --------------------------------------------------------------------------- ablation
# Every variant starts from the reframed image (the main model's input), then removes
# one kind of information. "original_frame" puts the official canvas composition back.
def _rgba(path: Path) -> np.ndarray:
    return np.asarray(load_rgba(path))


def _on_white(rgb: np.ndarray, alpha: np.ndarray) -> Image.Image:
    a = alpha[..., None].astype(np.float32) / 255
    out = rgb.astype(np.float32) * a + 255 * (1 - a)
    return Image.fromarray(out.round().astype(np.uint8))


def original_frame(path: Path) -> Image.Image:
    return load_rgb(path, reframed=False)


def grayscale(path: Path) -> Image.Image:
    rgba = _rgba(path)
    gray = np.asarray(Image.fromarray(rgba[..., :3]).convert("L"))
    return _on_white(np.repeat(gray[..., None], 3, axis=2), rgba[..., 3])


def silhouette(path: Path) -> Image.Image:
    rgba = _rgba(path)
    return _on_white(np.full_like(rgba[..., :3], 90), rgba[..., 3])


def lineart(path: Path) -> Image.Image:
    gray = load_rgb(path).convert("L")
    edges = np.asarray(gray.filter(ImageFilter.FIND_EDGES))
    lines = np.where(edges > 24, 0, 255).astype(np.uint8)
    return Image.fromarray(lines).convert("RGB")


def blur(path: Path) -> Image.Image:
    return load_rgb(path).filter(ImageFilter.GaussianBlur(radius=10))


def shuffle_inside(path: Path) -> Image.Image:
    """Keep the silhouette and the colour histogram, destroy every internal pattern."""
    rgba = _rgba(path).copy()
    mask = rgba[..., 3] > 127
    seed = int(hashlib.sha1(path.name.encode()).hexdigest()[:8], 16)
    pixels = rgba[..., :3][mask]
    rgba[..., :3][mask] = pixels[np.random.default_rng(seed).permutation(len(pixels))]
    return _on_white(rgba[..., :3], np.where(mask, 255, 0).astype(np.uint8))


# (key, Japanese label, loader). "base" reuses the main feature file.
VARIANTS: list[tuple[str, str, Callable[[Path], Image.Image] | None]] = [
    ("base", "大きさをそろえた画像（本命の入力）", None),
    ("original_frame", "元の構図のまま（大きさ・位置の情報あり）", original_frame),
    ("grayscale", "白黒（色を消す）", grayscale),
    ("blur", "ぼかし（細かい描き込みを消す）", blur),
    ("shuffle", "シルエット＋色（模様を消す）", shuffle_inside),
    ("lineart", "線画だけ（色と塗りを消す）", lineart),
    ("silhouette", "シルエットだけ（輪郭のみ）", silhouette),
]


def run_ablation(data: Path, out: Path, device: str, seeds: int) -> None:
    df = load_table(data, LABEL, include_forms=False)
    paths = [data / p for p in df["image_path"]]
    y = df[LABEL].to_numpy()
    groups_arr = df["family_id"].to_numpy()
    feat_dir = Path("data/features/ablation_reframed")
    feat_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, list[dict[str, float]]] = {}
    for key, label, loader in VARIANTS:
        if loader is None:
            npz = np.load(MAIN_FEATURES, allow_pickle=True)
            base_meta = validate_base_features(npz, data)
            x = aligned_features(npz, df)
        else:
            # Do not silently reuse a cache whose source images or preprocessing may
            # have changed. Each invocation extracts this variant from current inputs.
            info = {}
            x = embed(paths, BACKBONE, device, BATCH_SIZE, loader, IMG_SIZE, info)["clsmean"]
            if info["weights_sha256"] != base_meta["weights_sha256"]:
                raise ValueError("backbone weights differ from base features")
            meta = provenance.metadata(
                data,
                df["page_id"],
                variant=key,
                backbone=BACKBONE,
                img_size=IMG_SIZE,
                pool="clsmean",
                weights=info["weights_sha256"],
            )
            meta["resolved_data_config"] = info["resolved_data_config"]
            provenance.save_features(feat_dir / f"{key}.npz", df["page_id"], x, meta)
        per_seed = []
        for seed in range(seeds):
            pred = np.empty_like(y)
            for tr, te in family_kfold(df, LABEL, seed=seed):
                pred[te], _ = fit_predict(x[tr], y[tr], x[te], groups_arr[tr], None)
            per_seed.append(ordinal_metrics(y, pred))
        results[label] = per_seed
        acc = np.mean([m["accuracy"] for m in per_seed])
        print(f"{key:10s} accuracy {acc:.3f}", flush=True)
        # Example of what the model saw, for the dashboard.
        sample = data / df.loc[df["name"] == "ピカチュウ", "image_path"].iloc[0]
        (loader or load_rgb)(sample).resize((200, 200)).save(out / f"ablation_{key}.jpg")
    (out / "ablation.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    chance = float(pd.Series(y).value_counts(normalize=True).max())
    report.comparison(results, out / "ablation.png", chance)


# ------------------------------------------------------------------- out-of-fold model
def aligned_features(npz, df: pd.DataFrame) -> np.ndarray:
    ids = npz["page_id"].astype(str)
    if len(ids) != len(npz["x"]) or len(set(ids)) != len(ids):
        raise ValueError("invalid or duplicate feature page IDs")
    index = {pid: i for i, pid in enumerate(ids)}
    if not set(df["page_id"]).issubset(index):
        raise ValueError("features missing required page IDs")
    return npz["x"][[index[p] for p in df["page_id"]]]


def validate_base_features(npz, data: Path) -> dict:
    meta = provenance.validate(
        npz, data, {"backbone": BACKBONE, "img_size": IMG_SIZE, "pool": "clsmean"}
    )
    if meta.get("variant") not in ("base", "reframed"):
        raise ValueError("analysis needs reframed base features, not an altered variant")
    return meta


def oof_models(data: Path) -> tuple[pd.DataFrame, np.ndarray, list, np.ndarray]:
    """Seed-0 family folds: per-image out-of-fold probabilities and the fold models."""
    df = load_table(data, LABEL, include_forms=False)
    npz = np.load(MAIN_FEATURES, allow_pickle=True)
    validate_base_features(npz, data)
    x = aligned_features(npz, df)
    y = df[LABEL].to_numpy()
    proba = np.zeros((len(y), NUM_GENERATIONS))
    fold_of = np.full(len(y), -1)
    models = []
    groups = df["family_id"].to_numpy()
    for fold, (tr, te) in enumerate(family_kfold(df, LABEL, seed=0)):
        # Same nested, family-grouped C search as pokegen-probe --C auto.
        search = GridSearchCV(
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
            {"logisticregression__C": C_GRID},
            scoring="neg_mean_absolute_error",
            cv=GroupKFold(n_splits=3),
            n_jobs=-1,
        )
        search.fit(x[tr], y[tr], groups=groups[tr])
        clf = search.best_estimator_
        proba[te] = clf.predict_proba(x[te])
        fold_of[te] = fold
        models.append(clf)
    df = df.assign(pred=GENS[proba.argmax(1)], p_true=proba[np.arange(len(y)), y - 1], fold=fold_of)
    return df, x, models, proba


# ------------------------------------------------------------------------- patch maps
def patch_logit_contributions(patches: np.ndarray, scaler, lr, gen: int) -> np.ndarray:
    """Decompose the class-centered mean-patch logit, including centering."""
    dim = patches.shape[1]
    w = lr.coef_[:, dim:] / scaler.scale_[dim:]
    w = w - w.mean(axis=0, keepdims=True)
    return ((patches - scaler.mean_[dim:]) @ w[gen - 1]) / len(patches)


@torch.no_grad()
def patch_contributions(
    paths: list[Path], clf, gens: list[int], device: str, model=None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Exact per-patch logit contributions of the mean-patch half of the features.

    The probe is linear: logit_k = sum_j W_kj (x_j - mu_j) / s_j + b_k, and the second half
    of x is the mean of N patch tokens. Patch i contributes (1/N) times the dot
    product of (p_i - mu) and (W_k / s). Subtracting the average over classes leaves
    what the softmax actually sees.
    """
    kwargs = {"img_size": IMG_SIZE} if IMG_SIZE and BACKBONE.startswith("vit_") else {}
    if model is None:
        model = (
            timm.create_model(BACKBONE, pretrained=True, num_classes=0, **kwargs).eval().to(device)
        )
    cfg = timm.data.resolve_data_config({}, model=model)
    if IMG_SIZE:
        cfg["input_size"] = (3, IMG_SIZE, IMG_SIZE)
    transform = timm.data.create_transform(**cfg)
    scaler, lr = clf[0], clf[-1]
    out = []
    for path, gen in zip(paths, gens, strict=True):
        tokens = model.forward_features(transform(load_rgb(path))[None].to(device))[0]
        patches = tokens[model.num_prefix_tokens :].cpu().numpy()
        side = int(round(np.sqrt(len(patches))))
        contrib = patch_logit_contributions(patches, scaler, lr, gen)
        alpha = np.asarray(load_rgba(path).resize((side, side)))[..., 3]
        out.append((contrib.reshape(side, side), alpha > 40))
    return out


def run_patchmap(data: Path, out: Path, device: str, per_gen: int) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    df, _, models, _ = oof_models(data)
    hits = df[df["pred"] == df[LABEL]].sort_values("p_true", ascending=False)
    picks = (
        hits.groupby(LABEL).head(per_gen).sort_values([LABEL, "p_true"], ascending=[True, False])
    )
    # Diverging: blue (pushes away) <-> gray midpoint <-> red (pushes toward).
    cmap = LinearSegmentedColormap.from_list(
        "div", ["#256abf", "#86b6ef", "#f0efec", "#ec835a", "#d03b3b"]
    )
    report.style()
    kwargs = {"img_size": IMG_SIZE} if IMG_SIZE and BACKBONE.startswith("vit_") else {}
    model = timm.create_model(BACKBONE, pretrained=True, num_classes=0, **kwargs).eval().to(device)
    with np.load(MAIN_FEATURES, allow_pickle=True) as npz:
        meta = validate_base_features(npz, data)
    if provenance.model_hash(model) != meta["weights_sha256"]:
        raise ValueError("backbone weights differ from stored features")
    fig, axes = plt.subplots(
        NUM_GENERATIONS, per_gen, figsize=(2.8 * per_gen, 2.2 * 9), squeeze=False
    )
    for row, gen in enumerate(GENS):
        sub = picks[picks[LABEL] == gen]
        maps = []
        for r in sub.itertuples():
            maps += patch_contributions([data / r.image_path], models[r.fold], [gen], device, model)
        for col in range(per_gen):
            ax_map = axes[row, col]
            ax_map.set_axis_off()
            if col >= len(sub):
                continue
            r = sub.iloc[col]
            contrib, fg = maps[col]
            lim = np.abs(contrib[fg]).max() or 1
            shown = np.where(fg, contrib, np.nan)
            ax_map.imshow(
                shown,
                cmap=cmap,
                vmin=-lim,
                vmax=lim,
                interpolation="nearest",
            )
            ax_map.set_title(
                f"{gen}世代 {r['name']}（確信度 {r['p_true']:.0%}）", fontsize=8, loc="left"
            )
    fig.suptitle(
        "どこが「その世代っぽさ」を押し上げたか（赤＝押し上げ、青＝押し下げ）",
        x=0.01,
        ha="left",
        weight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out / "patchmap.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"patchmap: {out / 'patchmap.png'}")


# ------------------------------------------------------------------ typical + t-SNE map
def run_typical(data: Path, out: Path) -> None:
    import matplotlib.pyplot as plt

    df, x, _, proba = oof_models(data)
    rows = []
    for gen in GENS:
        g = df[df[LABEL] == gen].sort_values("p_true", ascending=False)
        rows += [g.head(5).assign(kind="typical"), g.tail(3).assign(kind="atypical")]
    pd.concat(rows)[
        ["page_id", "name", "subname", LABEL, "pred", "p_true", "kind", "image_path"]
    ].to_csv(out / "typical.csv", index=False)

    xy = TSNE(n_components=2, perplexity=30, random_state=0, init="pca").fit_transform(
        PCA(n_components=50, random_state=0).fit_transform(StandardScaler().fit_transform(x))
    )
    report.style()
    fig, axes = plt.subplots(3, 3, figsize=(10, 10), sharex=True, sharey=True)
    y = df[LABEL].to_numpy()
    for ax, gen in zip(axes.flat, GENS, strict=True):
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
    fig.suptitle(
        "特徴空間の地図（t-SNE）: 近い点ほどモデルにとって似た見た目",
        x=0.01,
        ha="left",
        weight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "tsne.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"typical: {out / 'typical.csv'}, map: {out / 'tsne.png'}")


# ---------------------------------------------------------------- interpretable stats
STAT_LABELS = {
    "fg_ratio": "体の詰まり具合（外接正方形に占める割合）",
    "mean_saturation": "彩度（あざやかさ）",
    "std_saturation": "彩度のばらつき",
    "mean_value": "明るさ",
    "n_colors_q": "色の数",
    "edge_density": "線・描き込みの細かさ",
}


def run_stats(data: Path, out: Path) -> None:
    import matplotlib.pyplot as plt

    df, _, _, _ = oof_models(data)
    npz = np.load("data/features/handcrafted__reframed.npz", allow_pickle=True)
    provenance.validate(
        npz, data, {"backbone": "handcrafted", "pool": "handcrafted", "variant": "reframed"}
    )
    h = pd.DataFrame(aligned_features(npz, df), columns=HANDCRAFTED_NAMES)
    report.style()
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
    summary = {}
    for ax, name in zip(axes.flat, HANDCRAFTED_NAMES, strict=True):
        by_true = h[name].groupby(df[LABEL]).mean().reindex(GENS)
        by_pred = h[name].groupby(df["pred"]).mean().reindex(GENS)
        rho_true = spearmanr(h[name], df[LABEL]).statistic
        rho_pred = spearmanr(h[name], df["pred"]).statistic
        summary[name] = {"rho_true": float(rho_true), "rho_pred": float(rho_pred)}
        ax.plot(GENS, by_true, color=report.SERIES_1, marker="o", ms=4, label="本当の世代ごと")
        ax.plot(GENS, by_pred, color=report.SERIES_2, marker="o", ms=4, label="モデルの答えごと")
        ax.set_title(STAT_LABELS[name], loc="left", fontsize=10)
        ax.text(
            0.02,
            0.97,
            f"順位相関  本当 {rho_true:+.2f} / 答え {rho_pred:+.2f}",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
            color=report.TEXT_2,
        )
        ax.set_xticks(GENS)
        ax.set_xlabel("世代")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2)
    fig.suptitle("わかりやすい画像の指標と世代の関係（平均値）", x=0.01, ha="left", weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "stats.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    (out / "stats.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    global BACKBONE, MAIN_FEATURES, IMG_SIZE, BATCH_SIZE
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["ablation", "patchmap", "typical", "stats", "all"])
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("runs/analysis"))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--per-gen", type=int, default=2)
    parser.add_argument("--backbone", default=BACKBONE)
    parser.add_argument("--features", type=Path, default=MAIN_FEATURES)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    BACKBONE, MAIN_FEATURES, IMG_SIZE = args.backbone, args.features, args.img_size
    BATCH_SIZE = args.batch_size
    args.out.mkdir(parents=True, exist_ok=True)
    report.style()
    if args.what in ("ablation", "all"):
        run_ablation(args.data, args.out, args.device, args.seeds)
    if args.what in ("patchmap", "all"):
        run_patchmap(args.data, args.out, args.device, args.per_gen)
    if args.what in ("typical", "all"):
        run_typical(args.data, args.out)
    if args.what in ("stats", "all"):
        run_stats(args.data, args.out)


if __name__ == "__main__":
    main()
