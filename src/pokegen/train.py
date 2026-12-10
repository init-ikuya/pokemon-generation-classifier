"""Fine-tune a timm backbone to predict the debut generation.

Evaluation follows the same family-grouped folds as the linear probe. Inside each training
fold another family-grouped slice is held out for epoch selection, so the test fold is
never used to pick a checkpoint.

Outputs runs/<name>/ with config.json, metrics.json (per fold + pooled),
predictions.csv (one row per test image) and history.csv (per fold and epoch; the
`selected` row is the checkpoint used on the test fold). Plot with `pokegen-report`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from pokegen import provenance
from pokegen.dataset import PokemonImages, load_table
from pokegen.labels import NUM_GENERATIONS
from pokegen.ordinal import corn_loss, corn_predict, ordinal_metrics
from pokegen.split import family_kfold


class GenerationModel(nn.Module):
    def __init__(self, backbone: str, loss: str, img_size: int, pool: str = "default"):
        super().__init__()
        kwargs = {"img_size": img_size} if "vit" in backbone else {}
        self.backbone = timm.create_model(backbone, pretrained=True, num_classes=0, **kwargs)
        self.n_prefix = getattr(self.backbone, "num_prefix_tokens", 0)
        if pool == "clsmean" and not self.n_prefix:
            raise ValueError(f"{backbone} has no prefix tokens; clsmean pooling needs a ViT")
        self.pool = pool
        width = self.backbone.num_features * (2 if pool == "clsmean" else 1)
        # CORN needs K-1 conditional logits; cross-entropy needs K.
        out = NUM_GENERATIONS - 1 if loss == "corn" else NUM_GENERATIONS
        self.head = nn.Linear(width, out)
        self.loss_name = loss

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone.forward_features(x)
        if self.pool == "clsmean":
            # Same pooling as the strongest frozen probe (see features.embed).
            feats = torch.cat([tokens[:, 0], tokens[:, self.n_prefix :].mean(dim=1)], dim=1)
        else:
            feats = self.backbone.forward_head(tokens, pre_logits=True)
        return self.head(feats)

    def loss(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return corn_loss(logits, y) if self.loss_name == "corn" else F.cross_entropy(logits, y)

    def predict(self, logits: torch.Tensor) -> torch.Tensor:
        return corn_predict(logits) if self.loss_name == "corn" else logits.argmax(dim=1)


def make_transforms(model: GenerationModel, img_size: int) -> tuple[T.Compose, T.Compose]:
    cfg = timm.data.resolve_data_config({}, model=model.backbone)
    norm = T.Normalize(cfg["mean"], cfg["std"])
    # No colour jitter: palette is one of the signals under study.
    train = T.Compose(
        [
            T.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            norm,
        ]
    )
    interpolation = InterpolationMode(cfg.get("interpolation", "bilinear"))
    test = T.Compose(
        [
            T.Resize(img_size, interpolation=interpolation),
            T.CenterCrop(img_size),
            T.ToTensor(),
            norm,
        ]
    )
    return train, test


@torch.no_grad()
def evaluate(model: GenerationModel, loader: DataLoader, device: str) -> tuple[np.ndarray, float]:
    model.eval()
    preds, losses, counts = [], [], []
    for x, y in loader:
        logits = model(x.to(device))
        losses.append(model.loss(logits, y.to(device)).item())
        counts.append(len(y))
        preds.append(model.predict(logits).cpu().numpy())
    return np.concatenate(preds), float(np.average(losses, weights=counts))


def run_fold(args: argparse.Namespace, train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    torch.manual_seed(args.seed)
    model = GenerationModel(args.backbone, args.loss, args.img_size, args.pool).to(args.device)
    weights = provenance.model_hash(model.backbone)
    if getattr(args, "pretrained_weights_sha256", weights) != weights:
        raise ValueError("pretrained weights changed between folds")
    args.pretrained_weights_sha256 = weights
    train_tf, test_tf = make_transforms(model, args.img_size)

    inner = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=args.seed)
    tr_idx, va_idx = next(inner.split(train_df, groups=train_df["family_id"]))
    loaders = {
        name: DataLoader(
            PokemonImages(df, args.data, args.label, tf, args.frame == "reframed"),
            batch_size=args.batch_size,
            shuffle=name == "train",
            num_workers=args.workers,
        )
        for name, df, tf in [
            ("train", train_df.iloc[tr_idx], train_tf),
            ("val", train_df.iloc[va_idx], test_tf),
            ("test", test_df, test_tf),
        ]
    }

    optim = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": args.lr},
            {"params": model.head.parameters(), "lr": args.lr * args.head_lr_mult},
        ],
        weight_decay=0.05,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=args.epochs * len(loaders["train"])
    )

    # Lower is better for both criteria; ties on MAE (common, it moves in 1/n steps) fall
    # back to val loss.
    best_key, best_state, best_epoch = (float("inf"), float("inf")), None, 0
    history = []
    for epoch in range(args.epochs):
        model.train()
        # Warm up the head on frozen features first so the random head does not wreck
        # the pretrained backbone.
        model.backbone.requires_grad_(epoch >= args.freeze_epochs)
        batch_losses, batch_counts = [], []
        for x, y in loaders["train"]:
            loss = model.loss(model(x.to(args.device)), y.to(args.device))
            optim.zero_grad()
            loss.backward()
            optim.step()
            sched.step()
            batch_losses.append(loss.item())
            batch_counts.append(len(y))
        va_pred, va_loss = evaluate(model, loaders["val"], args.device)
        va_mae = float(np.abs(va_pred - loaders["val"].dataset.targets.numpy()).mean())
        train_loss = float(np.average(batch_losses, weights=batch_counts))
        history.append(
            {"epoch": epoch + 1, "train_loss": train_loss, "val_loss": va_loss, "val_mae": va_mae}
        )
        print(
            f"  epoch {epoch + 1:2d} train_loss={train_loss:.3f} "
            f"val_loss={va_loss:.3f} val_mae={va_mae:.3f}",
            flush=True,
        )
        key = (va_mae, va_loss) if args.select_by == "val_mae" else (va_loss, va_mae)
        if key < best_key:
            best_key, best_epoch = key, epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    for h in history:
        h["selected"] = h["epoch"] == best_epoch
    model.load_state_dict(best_state)
    pred, _ = evaluate(model, loaders["test"], args.device)
    return pred + 1, history  # back to 1-indexed generations


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except subprocess.CalledProcessError:
        return "uncommitted"


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--name", default=None)
    parser.add_argument("--backbone", default="vit_small_patch14_dinov2.lvd142m")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--label", choices=["species_gen", "design_gen"], default="species_gen")
    parser.add_argument("--include-forms", action="store_true")
    parser.add_argument("--loss", choices=["ce", "corn"], default="ce")
    parser.add_argument("--frame", choices=["reframed", "original"], default="reframed")
    parser.add_argument(
        "--pool",
        choices=["default", "clsmean"],
        default="default",
        help="clsmean = [CLS, mean(patch tokens)], the best frozen-probe pooling",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--only-fold", type=int, default=None, help="run a single fold (debug)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--head-lr-mult", type=float, default=50.0)
    parser.add_argument(
        "--select-by",
        choices=["val_mae", "val_loss"],
        default="val_mae",
        help="checkpoint criterion; val loss bottoms out epochs before val MAE does",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()

    name = args.name or f"{time.strftime('%Y%m%d-%H%M%S')}-{args.loss}-{args.label}"
    out = args.runs / name
    out.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["git_sha"] = git_sha()
    config["source_sha256"] = source_hash()
    (out / "config.json").write_text(json.dumps(config, indent=2))

    df = load_table(args.data, args.label, args.include_forms)
    config["data"] = str(args.data)
    config["dataset_signature"] = provenance.data_signature(args.data, df["page_id"])
    config["environment"] = provenance.environment()
    y = df[args.label].to_numpy()
    pred = np.zeros_like(y)
    fold_of = np.full(len(y), -1)
    metrics = {"folds": {}}
    history = []
    for fold, (tr, te) in enumerate(family_kfold(df, args.label, args.folds, args.seed)):
        if args.only_fold is not None and fold != args.only_fold:
            continue
        print(f"fold {fold}: train={len(tr)} test={len(te)}", flush=True)
        pred[te], fold_history = run_fold(args, df.iloc[tr].reset_index(drop=True), df.iloc[te])
        config["pretrained_weights_sha256"] = args.pretrained_weights_sha256
        (out / "config.json").write_text(json.dumps(config, indent=2))
        history += [{"fold": fold, **h} for h in fold_history]
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        fold_of[te] = fold
        metrics["folds"][fold] = ordinal_metrics(y[te], pred[te])
        print(f"fold {fold}: {metrics['folds'][fold]}", flush=True)

    done = fold_of >= 0
    metrics["pooled"] = ordinal_metrics(y[done], pred[done]) | {"n": int(done.sum())}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    df.assign(pred=pred, fold=fold_of)[done][
        ["page_id", "name", "subname", "family_id", args.label, "pred", "fold", "image_path"]
    ].to_csv(out / "predictions.csv", index=False)
    print(json.dumps(metrics["pooled"], indent=2, default=float))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
