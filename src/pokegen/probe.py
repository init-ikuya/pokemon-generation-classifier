"""Linear probe on precomputed features with family-grouped or temporal evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pokegen import provenance
from pokegen.ordinal import ordinal_metrics
from pokegen.split import family_kfold, temporal_split


def load(
    data: Path, features: Path, label: str, base_only: bool
) -> tuple[pd.DataFrame, np.ndarray]:
    # dataset.csv, not manifest.csv: its family_id also groups forms outside the tree.
    df = pd.read_csv(data / "dataset.csv", dtype={"page_id": str})
    feats = np.load(features, allow_pickle=True)
    ids = feats["page_id"].astype(str)
    if len(set(ids)) != len(ids) or df["page_id"].duplicated().any():
        raise ValueError("duplicate page_id in dataset or features")
    if len(ids) != len(feats["x"]):
        raise ValueError("feature rows and page IDs have different lengths")
    order = {pid: i for i, pid in enumerate(ids)}
    if base_only:
        df = df[df["form_index"] == 0]
    df = df.dropna(subset=[label]).reset_index(drop=True)
    missing = set(df["page_id"]) - set(order)
    if missing:
        raise ValueError(f"features missing {len(missing)} required page IDs")
    provenance.validate(feats, data)
    df[label] = df[label].astype(int)
    x = feats["x"][[order[pid] for pid in df["page_id"]]]
    return df, x


C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]


def fit_predict(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    groups: np.ndarray | None = None,
    c: float | None = 0.5,
) -> tuple[np.ndarray, float]:
    """Fit on the training fold and predict the test fold.

    c=None picks C by an inner family-grouped 3-fold CV on the training fold only (lower
    MAE wins), so feature sets of different width are compared at their own best
    regularisation without touching the test fold.
    """
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=c or 1.0))
    if c is None:
        search = GridSearchCV(
            clf,
            {"logisticregression__C": C_GRID},
            scoring="neg_mean_absolute_error",
            cv=GroupKFold(n_splits=3),
            n_jobs=-1,
        )
        search.fit(x_tr, y_tr, groups=groups)
        clf, c = search.best_estimator_, search.best_params_["logisticregression__C"]
    else:
        clf.fit(x_tr, y_tr)
    return clf.predict(x_te), c


def save_run(
    args: argparse.Namespace,
    df: pd.DataFrame,
    pred: np.ndarray,
    fold: np.ndarray,
    folds: dict[int, dict[str, float]],
    result: dict,
) -> None:
    """Write the same layout as pokegen-train so pokegen-report can plot a probe."""
    out = args.save_run
    out.mkdir(parents=True, exist_ok=True)
    config = {
        "kind": "probe",
        "features": args.features.name,
        "label": args.label,
        "include_forms": args.include_forms,
        "C": args.C,
        "seeds": args.seeds,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    metrics = {"folds": folds, "pooled": result["seeds"][0], "seeds": result["seeds"]}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    df.assign(pred=pred, fold=fold)[
        ["page_id", "name", "subname", "family_id", args.label, "pred", "fold", "image_path"]
    ].to_csv(out / "predictions.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path, help="npz produced by pokegen-features")
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--label", choices=["species_gen", "design_gen"], default="species_gen")
    parser.add_argument("--include-forms", action="store_true")
    parser.add_argument("--mode", choices=["kfold", "temporal"], default="kfold")
    parser.add_argument("--seeds", type=int, default=5, help="repeat k-fold with seeds 0..N-1")
    parser.add_argument("--out", type=Path, default=None, help="write the result JSON here")
    parser.add_argument(
        "--save-run",
        type=Path,
        default=None,
        help="also write a run folder (config/metrics/predictions of seed 0) for pokegen-report",
    )
    parser.add_argument(
        "--C", default="0.5", help='LR inverse regularisation, or "auto" for nested selection'
    )
    args = parser.parse_args()
    c = None if args.C == "auto" else float(args.C)

    df, x = load(args.data, args.features, args.label, base_only=not args.include_forms)
    y = df[args.label].to_numpy()

    if args.mode == "kfold":
        # One k-fold is too noisy to rank models (per-fold QWK spans ~0.3), so repeat it
        # with different family-to-fold assignments and report the spread across seeds.
        per_seed, chosen_c = {}, []
        groups = df["family_id"].to_numpy()
        seed0_pred, seed0_fold, seed0_folds = None, np.full(len(y), -1), {}
        for seed in range(args.seeds):
            pred = np.empty_like(y)
            for fold, (tr, te) in enumerate(family_kfold(df, args.label, seed=seed)):
                pred[te], used_c = fit_predict(x[tr], y[tr], x[te], groups[tr], c)
                chosen_c.append(used_c)
                if seed == 0:
                    seed0_fold[te] = fold
                    seed0_folds[fold] = ordinal_metrics(y[te], pred[te])
            per_seed[seed] = ordinal_metrics(y, pred)
            if seed == 0:
                seed0_pred = pred.copy()
        keys = per_seed[0].keys()
        result = {
            "features": args.features.name,
            "label": args.label,
            "include_forms": args.include_forms,
            "n": len(y),
            "C": args.C,
            "chosen_C": chosen_c,
            "mean": {k: float(np.mean([m[k] for m in per_seed.values()])) for k in keys},
            "std": {k: float(np.std([m[k] for m in per_seed.values()])) for k in keys},
            "seeds": per_seed,
        }
        if args.save_run:
            save_run(args, df, seed0_pred, seed0_fold, seed0_folds, result)
    else:
        result = {}
        for k in range(2, int(y.max())):
            tr, te = temporal_split(df, args.label, train_until=k)
            # A classifier cannot emit an unseen class; report how far the guesses land.
            p, _ = fit_predict(x[tr], y[tr], x[te], df["family_id"].to_numpy()[tr], c)
            # Compare against the training prior: a value well above it means unseen designs
            # are pushed toward the newest era, i.e. design drift has a direction.
            result[f"train<=g{k}->g{k + 1}"] = {
                "n_test": len(te),
                "mean_pred": float(p.mean()),
                "frac_pred_latest_seen": float(np.mean(p == k)),
                "train_frac_latest_seen": float(np.mean(y[tr] == k)),
            }

    text = json.dumps(result, indent=2, ensure_ascii=False, default=float)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
