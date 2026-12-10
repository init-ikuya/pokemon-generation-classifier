"""Plot runs: learning curves, confusion matrix, per-generation accuracy, model comparison.

    uv run pokegen-report runs/probe-dinov2-s-clsmean runs/ce-mae-s0 runs/ce-mae-s1

Per-run figures go to <run>/figures/. Runs whose names differ only by "-s<seed>" are
grouped, and a probe run contributes all of its seeds. Figures are static PNGs, so values
that matter are printed on the chart (cell counts, n per generation) instead of tooltips.
Labels are Japanese (Hiragino Sans on macOS, falls back to DejaVu Sans).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from pokegen.labels import NUM_GENERATIONS  # noqa: E402

# Reference palette (dataviz skill, light mode). Roles, not raw colours, are used below.
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SERIES_1 = "#2a78d6"  # categorical slot 1 (blue): training / the measured value
SERIES_2 = "#eb6834"  # categorical slot 2 (orange): validation
BLUE_250 = "#86b6ef"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", [SURFACE, "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)
GENS = np.arange(1, NUM_GENERATIONS + 1)
SEED_SUFFIX = re.compile(r"-s\d+$")

# Plain-language names for the setups used so far; unknown names are shown as-is.
DISPLAY_NAMES = {
    "probe-dinov2-b-reframed": "★ DINOv2-B 固定（大きさをそろえた画像）＋線形分類",
    "probe-dinov2-s-reframed": "DINOv2-S 固定（大きさをそろえた画像）＋線形分類",
    "probe-handcrafted-reframed": "手作り特徴（大きさをそろえた画像）＋線形分類",
    "probe-handcrafted": "手作り特徴（色・線など6個）＋線形分類",
    "probe-dinov2-s-cls": "DINOv2-S 固定（CLSのみ）＋線形分類",
    "probe-dinov2-s-clsmean": "DINOv2-S 固定（元の構図のまま）＋線形分類",
    "probe-dinov2-b-clsmean": "DINOv2-B 固定（元の構図のまま）＋線形分類",
    "ce-species-base": "ファインチューニング CE（旧: lossで選択）",
    "corn-species-base": "ファインチューニング CORN（旧: lossで選択）",
    "ce-mae": "ファインチューニング CE（CLSのみ）",
    "corn-mae": "ファインチューニング CORN（CLSのみ）",
    "ce-mae-clsmean": "ファインチューニング CE（元の構図、CLS＋パッチ平均）",
    "corn-mae-clsmean": "ファインチューニング CORN（元の構図、CLS＋パッチ平均）",
}


def display_name(run_or_group: str) -> str:
    group = SEED_SUFFIX.sub("", run_or_group)
    return DISPLAY_NAMES.get(group, group)


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Hiragino Sans", "DejaVu Sans"],
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "font.size": 9,
            "legend.frameon": False,
            "legend.labelcolor": TEXT,
            "lines.linewidth": 2,
        }
    )


def _label_column(run: Path) -> str:
    return json.loads((run / "config.json").read_text())["label"]


def learning_curves(run: Path, out: Path) -> Path:
    hist = pd.read_csv(run / "history.csv")
    freeze = json.loads((run / "config.json").read_text()).get("freeze_epochs", 0)
    folds = sorted(hist["fold"].unique())
    fig, axes = plt.subplots(
        2,
        len(folds),
        figsize=(2.6 * len(folds) + 0.6, 5.4),
        sharex=True,
        sharey="row",
        squeeze=False,
    )
    for col, fold in enumerate(folds):
        h = hist[hist["fold"] == fold]
        sel = h[h["selected"]]["epoch"].iloc[0]
        for row, ax in enumerate(axes[:, col]):
            if freeze:
                ax.axvspan(0.5, freeze + 0.5, color=GRID, alpha=0.5, lw=0)
            ax.axvline(sel, color=TEXT_2, lw=1, ls=(0, (3, 3)))
            if row == 0:
                ax.plot(h["epoch"], h["train_loss"], color=SERIES_1, label="訓練データ")
                ax.plot(h["epoch"], h["val_loss"], color=SERIES_2, label="検証データ")
                ax.set_title(f"分割 {fold}")
                # Flip the label to the left of the line when it would run off the panel.
                late = sel > h["epoch"].max() * 0.7
                ax.text(
                    sel,
                    1.0,
                    "採用 " if late else " 採用",
                    transform=ax.get_xaxis_transform(),
                    color=TEXT_2,
                    fontsize=8,
                    va="top",
                    ha="right" if late else "left",
                )
            else:
                ax.plot(
                    h["epoch"],
                    h["val_mae"],
                    color=SERIES_2,
                    marker="o",
                    ms=4,
                    markeredgecolor=SURFACE,
                    markeredgewidth=1,
                )
                ax.set_xlabel("エポック（学習の周回数）")
    axes[0, 0].set_ylabel("loss（間違いの大きさ）")
    axes[1, 0].set_ylabel("検証データの平均ズレ（世代）")
    if freeze:
        ax0 = axes[0, 0]
        ax0.text(
            freeze / 2 + 0.5,
            0.02,
            "分類部分\nだけ学習",
            transform=ax0.get_xaxis_transform(),
            ha="center",
            va="bottom",
            color=TEXT_2,
            fontsize=7,
        )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2)
    fig.suptitle(
        f"学習曲線 — {display_name(run.name)}", x=0.01, ha="left", color=TEXT, weight="bold"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = out / "learning_curves.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path


def confusion(run: Path, out: Path) -> Path:
    label = _label_column(run)
    p = pd.read_csv(run / "predictions.csv")
    counts = pd.crosstab(p[label], p["pred"]).reindex(index=GENS, columns=GENS, fill_value=0)
    share = counts.div(counts.sum(axis=1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(6.6, 5.8))
    im = ax.imshow(share.to_numpy(), cmap=SEQUENTIAL, vmin=0, vmax=1)
    ax.grid(False)
    for i in range(NUM_GENERATIONS):
        for j in range(NUM_GENERATIONS):
            c = counts.iat[i, j]
            if c:
                ax.text(
                    j,
                    i,
                    c,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=SURFACE if share.iat[i, j] > 0.45 else TEXT,
                )
    ax.set_xticks(range(NUM_GENERATIONS), [f"{g}" for g in GENS])
    row_n = counts.sum(axis=1)
    ax.set_yticks(range(NUM_GENERATIONS), [f"{g}世代（{n}匹）" for g, n in row_n.items()])
    ax.set_xlabel("モデルが答えた世代")
    ax.set_ylabel("本当の世代")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("その世代のうち、そこに答えた割合", color=TEXT_2)
    cb.outline.set_visible(False)
    ax.set_title("混同行列（数字は匹数、対角線が正解）", loc="left")
    fig.tight_layout()
    path = out / "confusion.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path


def per_generation(run: Path, out: Path) -> Path:
    label = _label_column(run)
    p = pd.read_csv(run / "predictions.csv")
    g = p.assign(err=(p["pred"] - p[label]).abs(), hit=p["pred"] == p[label]).groupby(label)
    stats = pd.DataFrame({"n": g.size(), "accuracy": g["hit"].mean(), "mae": g["err"].mean()})
    stats = stats.reindex(GENS)
    counts = stats["n"].fillna(0).astype(int)
    ticks = [f"{gen}世代\n{n}匹" for gen, n in zip(GENS, counts, strict=True)]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
    for ax, col, title in [
        (axes[0], "accuracy", "世代ごとの正解率"),
        (axes[1], "mae", "世代ごとの平均ズレ（何世代ずれたか）"),
    ]:
        ax.bar(GENS, stats[col], width=0.7, color=SERIES_1, edgecolor=SURFACE, linewidth=2)
        ax.set_xticks(GENS, ticks)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
        for x, v in zip(GENS, stats[col], strict=True):
            if v == v:
                ax.text(x, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=TEXT_2)
    axes[0].set_ylim(0, 1)
    fig.tight_layout()
    path = out / "per_generation.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path


def collect(sources: list[Path]) -> dict[str, list[dict[str, float]]]:
    """Group run folders by setup; each entry is one seed's pooled metrics."""
    groups: dict[str, list[dict[str, float]]] = {}
    for src in sources:
        metrics = json.loads((src / "metrics.json").read_text())
        seeds = list(metrics["seeds"].values()) if "seeds" in metrics else [metrics["pooled"]]
        groups.setdefault(SEED_SUFFIX.sub("", src.name), []).extend(seeds)
    return groups


def comparison(
    groups: dict[str, list[dict[str, float]]], out_path: Path, chance: float | None = None
) -> Path:
    names = list(groups)
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.7 * len(names) + 1.8), sharey=True)
    for ax, key, title in [
        (axes[0], "accuracy", "正解率（高いほど良い）"),
        (axes[1], "mae", "平均ズレ・世代（低いほど良い）"),
    ]:
        for y, name in enumerate(names):
            vals = [m[key] for m in groups[name]]
            mean, std = float(np.mean(vals)), float(np.std(vals))
            ax.plot([min(vals), max(vals)], [y, y], color=BLUE_250, lw=2, solid_capstyle="round")
            ax.scatter(
                vals,
                [y] * len(vals),
                s=28,
                color=BLUE_250,
                edgecolor=SURFACE,
                linewidth=1.5,
                zorder=3,
                label="各試行" if y == 0 else None,
            )
            ax.scatter(
                [mean],
                [y],
                s=80,
                color=SERIES_1,
                edgecolor=SURFACE,
                linewidth=2,
                zorder=4,
                label="平均" if y == 0 else None,
            )
            ax.text(
                mean,
                y + 0.32,
                f"{mean:.2f} ± {std:.2f}（{len(vals)}回）" if len(vals) > 1 else f"{mean:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color=TEXT,
                bbox={"boxstyle": "round,pad=0.15", "fc": SURFACE, "ec": "none"},
                zorder=5,
            )
        if key == "accuracy" and chance is not None:
            ax.axvline(chance, color=TEXT_2, lw=1, ls=(0, (3, 3)))
            ax.text(
                chance,
                -0.55,
                f" 一番多い世代を答え続けた場合 {chance:.2f}",
                color=TEXT_2,
                fontsize=8,
                va="bottom",
            )
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.7, len(names) - 0.2)
    axes[0].set_yticks(range(len(names)), [display_name(n) for n in names])
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return out_path


def chance_accuracy(run: Path) -> float:
    p = pd.read_csv(run / "predictions.csv")
    return float(p[_label_column(run)].value_counts(normalize=True).max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+", help="run folders (train or probe)")
    parser.add_argument("--compare-out", type=Path, default=Path("runs/comparison.png"))
    args = parser.parse_args()

    style()
    for run in args.runs:
        out = run / "figures"
        out.mkdir(exist_ok=True)
        if (run / "history.csv").exists():
            learning_curves(run, out)
        confusion(run, out)
        per_generation(run, out)
        print(f"{run}: figures in {out}")
    groups = collect(args.runs)
    if len(groups) > 1:
        comparison(groups, args.compare_out, chance_accuracy(args.runs[0]))
        print(f"comparison: {args.compare_out}")


if __name__ == "__main__":
    main()
