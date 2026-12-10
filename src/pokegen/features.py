"""Feature extraction: frozen backbone embeddings and hand-crafted style statistics.

Images are **reframed** by default: the body is cropped to its bounding box and scaled so
its longer side spans FILL of a square canvas. The official canvas composition (how big
the body is drawn and where) leaks a little generation signal (AGENTS.md, Analysis v1),
and the task is about design only. Pass --frame original for the untouched canvas;
reframed outputs carry a "__reframed" tag in their file names.

Hand-crafted features exist to test concrete hypotheses ("newer designs are more
saturated / use more colours / have busier outlines") against what the backbone learns.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from tqdm import tqdm

from pokegen import provenance

DEFAULT_BACKBONE = "vit_small_patch14_dinov2.lvd142m"
HANDCRAFTED_NAMES = [
    "fg_ratio",
    "mean_saturation",
    "std_saturation",
    "mean_value",
    "n_colors_q",
    "edge_density",
]


FILL = 0.9  # after reframing, the body's longer side spans this share of the canvas


def reframe(img: Image.Image) -> Image.Image:
    """Crop an RGBA image to the body and centre it at a fixed scale (aspect preserved)."""
    box = Image.fromarray((np.asarray(img)[..., 3] > 10).astype(np.uint8) * 255).getbbox()
    body = img.crop(box) if box else img
    side = round(max(body.size) / FILL)
    canvas = Image.new("RGBA", (side, side), (255, 255, 255, 0))
    canvas.paste(body, ((side - body.width) // 2, (side - body.height) // 2))
    return canvas.resize(img.size, Image.LANCZOS)


def load_rgba(path: Path, reframed: bool = True) -> Image.Image:
    img = Image.open(path).convert("RGBA")
    return reframe(img) if reframed else img


def load_rgb(path: Path, reframed: bool = True, background: int = 255) -> Image.Image:
    """Official artwork is RGBA on transparency; composite onto a fixed background."""
    img = load_rgba(path, reframed)
    bg = Image.new("RGBA", img.size, (background,) * 3 + (255,))
    return Image.alpha_composite(bg, img).convert("RGB")


def handcrafted(path: Path, reframed: bool = True) -> np.ndarray:
    rgba = np.asarray(load_rgba(path, reframed).resize((256, 256)))
    fg = rgba[..., 3] > 127
    hsv = np.asarray(Image.fromarray(rgba[..., :3]).convert("HSV")).astype(np.float32) / 255
    s, v = hsv[..., 1][fg], hsv[..., 2][fg]
    quant = (rgba[..., :3][fg] // 32).astype(np.int32)
    n_colors = len(np.unique(quant[:, 0] * 64 + quant[:, 1] * 8 + quant[:, 2]))
    gray = np.asarray(Image.fromarray(rgba[..., :3]).convert("L")).astype(np.float32)
    grad = np.hypot(np.diff(gray, axis=0)[:, :-1], np.diff(gray, axis=1)[:-1, :])
    edge_density = float((grad[fg[:-1, :-1]] > 40).mean()) if fg.any() else 0.0
    return np.array(
        [fg.mean(), s.mean(), s.std(), v.mean(), n_colors, edge_density], dtype=np.float32
    )


@torch.no_grad()
def embed(
    paths: list[Path],
    backbone: str,
    device: str,
    batch_size: int,
    loader: Callable[[Path], Image.Image] = load_rgb,
    img_size: int | None = None,
    model_info: dict | None = None,
) -> dict[str, np.ndarray]:
    """Return {"default": model's own pooled output, "clsmean": [CLS, mean(patch tokens)]}.

    "clsmean" follows the DINOv2 linear-eval heads (class token concatenated with
    average-pooled patch tokens) and is only produced for ViTs with prefix tokens.
    `loader` turns a file into the RGB image fed to the model (see pokegen.analysis for
    information-removing variants).
    """
    kwargs = {"img_size": img_size} if img_size and backbone.startswith("vit_") else {}
    model = timm.create_model(backbone, pretrained=True, num_classes=0, **kwargs).eval().to(device)
    if model_info is not None:
        model_info["weights_sha256"] = provenance.model_hash(model)
    cfg = timm.data.resolve_data_config({}, model=model)
    if img_size:
        cfg["input_size"] = (3, img_size, img_size)
    if model_info is not None:
        model_info["resolved_data_config"] = cfg
    transform = timm.data.create_transform(**cfg)
    n_prefix = getattr(model, "num_prefix_tokens", 0)
    out: dict[str, list[np.ndarray]] = {"default": [], "clsmean": []}
    for i in tqdm(range(0, len(paths), batch_size), desc=backbone):
        batch = torch.stack([transform(loader(p)) for p in paths[i : i + batch_size]])
        tokens = model.forward_features(batch.to(device))
        out["default"].append(model.forward_head(tokens, pre_logits=True).cpu().numpy())
        if n_prefix and tokens.ndim == 3:
            cls_mean = torch.cat([tokens[:, 0], tokens[:, n_prefix:].mean(dim=1)], dim=1)
            out["clsmean"].append(cls_mean.cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items() if v}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/features"))
    parser.add_argument(
        "--backbone",
        action="append",
        help=f"timm model name, repeatable (default {DEFAULT_BACKBONE})",
    )
    parser.add_argument("--skip-handcrafted", action="store_true")
    parser.add_argument("--frame", choices=["reframed", "original"], default="reframed")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()

    df = pd.read_csv(args.data / "manifest.csv", dtype={"page_id": str})
    paths = [args.data / p for p in df["image_path"]]
    page_ids = df["page_id"].to_numpy()
    args.out.mkdir(parents=True, exist_ok=True)

    reframed = args.frame == "reframed"
    tag = "__reframed" if reframed else ""
    if not args.skip_handcrafted:
        hand = np.stack([handcrafted(p, reframed) for p in tqdm(paths, desc="handcrafted")])
        meta = provenance.metadata(
            args.data,
            page_ids,
            variant=args.frame,
            backbone="handcrafted",
            img_size=256,
            pool="handcrafted",
        )
        provenance.save_features(
            args.out / f"handcrafted{tag}.npz",
            page_ids,
            hand,
            meta,
            names=np.array(HANDCRAFTED_NAMES),
        )

    for backbone in args.backbone or [DEFAULT_BACKBONE]:
        safe = backbone.replace("/", "_")
        loader = (lambda p: load_rgb(p, reframed)) if not reframed else load_rgb
        size_tag = f"__{args.img_size}px" if args.img_size else ""
        info = {}
        for pool, emb in embed(
            paths, backbone, args.device, args.batch_size, loader, args.img_size, info
        ).items():
            suffix = "" if pool == "default" else f"__{pool}"
            meta = provenance.metadata(
                args.data,
                page_ids,
                variant=args.frame,
                backbone=backbone,
                img_size=args.img_size,
                pool=pool,
                weights=info["weights_sha256"],
            )
            meta["resolved_data_config"] = info["resolved_data_config"]
            provenance.save_features(
                args.out / f"{safe}{tag}{size_tag}{suffix}.npz", page_ids, emb, meta
            )


if __name__ == "__main__":
    main()
