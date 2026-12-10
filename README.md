# pokegen: Estimating a Pokémon's debut generation from its artwork

Given one official artwork from [ポケモンずかん](https://zukan.pokemon.co.jp/), predict which
generation (1–9) the Pokémon debuted in.

> **Unofficial research project.** Not affiliated with, endorsed by, or sponsored by
> Nintendo, Creatures Inc., GAME FREAK inc., or The Pokémon Company. Pokémon and all
> related names and artwork are © Pokémon / Nintendo / Creatures Inc. / GAME FREAK inc.
> and trademarks of their owners.

## What is (not) in this repository

This repository contains **code, documentation and hand-verified metadata only**
(`overrides/evolutions.csv`: page ids and evolution corrections).

It does **not** contain, and must never contain:

- artwork, thumbnails, or scraped pages (`data/`)
- features, embeddings, predictions or trained weights computed from the artwork
- figures or HTML reports that show artwork (`runs/`, including `pokegen-dashboard` and
  `pokegen-analysis patchmap` outputs)

`.gitignore` excludes all of these, and `tests/test_public_safety.py` fails if any of
them becomes stageable. Charts that contain **no artwork** (metric plots, confusion
matrices) may be published by copying them into `docs/public/`, the only place where
images are allowed.

If you run the crawler yourself, you are responsible for complying with the site's terms
of use. Keep the default 1 request/second and use the data for personal research only.

## Pipeline and reproduction

Run these commands from the repository root. The crawler produces `data/raw/`, which is
not included in the repository. `data/` and `runs/` remain local and git-ignored.

```bash
uv sync
uv run pokegen-scrape --limit 5 --out data/smoke
uv run pokegen-scrape
uv run pokegen-verify
uv run python scripts/check_reference.py  # compare with the original experiment
```

The results below use 1,025 base-form images, species generation, and evolution-family
splits. Generate DINOv3 ViT-B features at 512 and 256 pixels, ConvNeXt-B features at
512 pixels, transformed-image features and handcrafted features, then generate the
224-pixel ConvNeXt-B features and evaluate them:

```bash
uv run python scripts/experiment.py
uv run python scripts/cnn224.py
uv run python scripts/evaluate.py
```

The scripts use paths relative to the repository root and write to
`runs/dinov3-reproduction/`. They use MPS when available, otherwise CPU. Feature
extraction downloads the pretrained weights if they are not cached; 512-pixel models
can be slow and memory-intensive. Evaluation repeats family-grouped five-fold CV for
seeds 0–4; each training fold selects logistic regression `C` using family-grouped
three-fold CV and MAE. It writes per-seed metrics and seed-0 predictions. Each invocation
of `evaluate.py` evaluates current feature files from scratch. Each feature archive
records hashes of the dataset, source images, preprocessing code and actual pretrained
weights, along with model settings, library versions and an extraction-session ID.
Evaluation rejects missing or mismatched provenance, including mixed sessions; run both
extraction scripts again after changing inputs or code. Files created before provenance
was added must be regenerated. An interrupted extraction cannot reuse stale results.

To reproduce the 256-pixel fine-tuning comparison and generate the plots:

```bash
uv run pokegen-train --runs runs/dinov3-reproduction --name finetune256 --backbone vit_base_patch16_dinov3.lvd1689m --img-size 256 --pool clsmean --epochs 5 --freeze-epochs 1 --batch-size 8 --workers 0
uv run python scripts/build_figures.py
uv run pokegen-probe runs/dinov3-reproduction/base.npz --mode temporal --C auto --out runs/dinov3-reproduction/temporal.json
```

The trainer refuses to overwrite an existing run; choose another name or move the old
run before repeating it. `build_figures.py` uses `finetune256` for its learning curves.
Its patch maps show model-derived heatmaps without overlaying the source artwork.
Image-derived outputs remain local under `runs/`.

The CLI can also extract a single feature set and run individual analyses:

```bash
uv run pokegen-features --backbone vit_base_patch16_dinov3.lvd1689m --img-size 512 --batch-size 8
uv run pokegen-probe data/features/vit_base_patch16_dinov3.lvd1689m__reframed__512px__clsmean.npz --C auto --seeds 5
uv run pokegen-analysis ablation --backbone vit_base_patch16_dinov3.lvd1689m --img-size 512 --features data/features/vit_base_patch16_dinov3.lvd1689m__reframed__512px__clsmean.npz
uv run pokegen-analysis patchmap --backbone vit_base_patch16_dinov3.lvd1689m --img-size 512 --features data/features/vit_base_patch16_dinov3.lvd1689m__reframed__512px__clsmean.npz
```

The 512-pixel ViT features concatenate the CLS token and the mean of the patch tokens;
register tokens are excluded. Ablation variants are freshly extracted; ensure the
provided base feature file also comes from the current data and preprocessing. The
reframing operation preserves alpha; features made before that correction must be
regenerated. The reference check compares the dataset and base-form image bytes with
`reference/experiment-20261208.json`. The original run did not record its pretrained
weight hash, so the historical weights cannot be independently verified. New runs
record the exact loaded weights; `pokegen-train` also records data and weight hashes.

## Results

Frozen models use five repetitions of family-grouped five-fold CV, reporting the mean
of each repetition's pooled predictions. ViT uses CLS + mean patch tokens, and ConvNeXt
uses its pooled output. Results are from the corrected alpha-preserving preprocessing.

| Features / model | Input | Accuracy | Within ±1 | MAE |
|---|---:|---:|---:|---:|
| Handcrafted (6 features) | 256 × 256 statistics | 24.9% | 40.5% | 2.40 |
| DINOv3 ViT-B, CLS only | 512 × 512 | 41.7% | 66.7% | 1.38 |
| DINOv3 ViT-B, CLS + patch mean | 256 × 256 | 37.3% | 64.0% | 1.46 |
| DINOv3 ViT-B, CLS + patch mean | 512 × 512 | 44.2% | 68.8% | 1.31 |
| DINOv3 ConvNeXt-B | 224 × 224 | 23.2% | 46.3% | 2.20 |
| DINOv3 ConvNeXt-B | 512 × 512 | 26.1% | 51.0% | 2.02 |

The 256-pixel fine-tuning comparison uses one seed-0 family-grouped five-fold split,
not five repeats. Each training fold reserves a family-grouped validation subset for
checkpoint selection. Five epochs are trained, with the first epoch backbone frozen. The historical loss
curves average batch means equally, so they are not precisely per-image means. The
minimum validation MAE was unique in every fold; correcting loss averaging does not
change the selected historical checkpoints. New training runs weight batch loss by size.

| ViT-B, 256 × 256 | Accuracy | Within ±1 | MAE |
|---|---:|---:|---:|
| Frozen + logistic regression | 36.8% | 64.5% | 1.44 |
| Fine-tuned + classification head | 38.4% | 63.4% | 1.42 |

| Input to frozen ViT-B, 512 × 512 | Accuracy | MAE |
|---|---:|---:|
| Reframed | 44.2% | 1.31 |
| Original canvas | 46.0% | 1.24 |
| Grayscale | 43.2% | 1.28 |
| Silhouette | 26.1% | 1.84 |
| Blurred | 27.2% | 2.01 |
| Line art | 29.9% | 1.70 |

## Roadmap

- [x] Crawler, labels, family-grouped / temporal splits, CORN, linear probe
- [x] Evolution edges, verified against PokeAPI (`overrides/evolutions.csv`)
- [x] Handcrafted and DINOv3 ViT / ConvNeXt probes, plus ViT fine-tuning
- [x] Fine-tuning script: 9-class CE (default) or CORN ordinal (`pokegen-train`)
- [ ] Fine-tuning results: CORN vs CE
- [x] Linear patch-contribution maps (CLS and bias excluded)
- [ ] `design_gen` evaluation on regional forms

## References

- CORN ordinal regression: Shi, Cao, Raschka, *Deep Neural Networks for Rank-Consistent Ordinal Regression Based on Conditional Probabilities*, 2021. <https://arxiv.org/abs/2111.08851>
- DINOv3: Siméoni et al., 2025. <https://arxiv.org/abs/2508.10104>
- DINOv2: Oquab et al., 2023. <https://arxiv.org/abs/2304.07193>
- `StratifiedGroupKFold`: <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html>
