# AGENTS.md

Guidance for coding agents (Claude Code, Codex, etc.) working in this repository.
`CLAUDE.md` simply imports this file. Edit this one.

## What this project is

A research project that estimates **which generation (1–9) a Pokémon debuted in** from a
single official artwork from [ポケモンずかん](https://zukan.pokemon.co.jp/).
The deliverable is the *findings* (which signals carry generation information and how far
they extrapolate), not just a high accuracy number. See `README.md` for the research
questions and how this differs from prior work.

## Commands

```bash
uv sync                                   # install
uv run pytest -q                          # tests (offline, fast)
uv run ruff check --fix . && uv run ruff format .

uv run pokegen-scrape --limit 5 --out data/smoke   # smoke-test the crawler (5 pages)
uv run pokegen-scrape                              # full crawl -> data/raw/ (~45 min, 1,321 pages)
uv run pokegen-scrape --finalize-only              # rebuild dataset.csv / evolutions.csv
uv run pokegen-verify                              # cross-check with PokeAPI (exit 1 on mismatch)
uv run pokegen-features                            # -> data/features/{handcrafted,<backbone>}.npz
uv run pokegen-probe data/features/vit_small_patch14_dinov2.lvd142m.npz
uv run pokegen-probe data/features/handcrafted.npz --mode temporal
uv run pokegen-train --only-fold 0 --epochs 2 --name smoke   # ~35 s on Apple MPS
uv run pokegen-train                                         # 5 folds x 15 epochs, CE (main)
uv run pokegen-train --loss corn                             # ordinal comparison
uv run pokegen-probe data/features/X.npz --C auto --save-run runs/probe-NAME   # probe as a run folder
uv run pokegen-report runs/A runs/B
#   -> runs/*/figures/{learning_curves,confusion,per_generation}.png + runs/comparison.png
uv run pokegen-dashboard                     # -> runs/dashboard.html: the whole story on one page
#   Contains artwork thumbnails: local viewing only, never publish or commit it.
```

Pipeline: `scrape` → `verify` → `features` → `probe` (frozen, seconds) → `train`
(fine-tune). Each `train` run writes `runs/<name>/{config.json,metrics.json,predictions.csv}`
(git-ignored). `config.json` records the git SHA, so commit before runs you want to cite.

Add dependencies with `uv add <pkg>` (never edit `pyproject.toml` by hand for deps).

## Layout

| Path | Role |
|---|---|
| `src/pokegen/labels.py` | dex number → generation; `species_gen` vs `design_gen` |
| `src/pokegen/scrape.py` | crawler for zukan detail pages (follows the "next" link, resumable) |
| `src/pokegen/evolution.py` | evolution edges reconstructed from the zukan evolution tree |
| `src/pokegen/verify.py` | generation / evolution cross-check against PokeAPI |
| `overrides/evolutions.csv` | hand-verified edge corrections (`add` / `remove` / `confirm` + reason) |
| `src/pokegen/split.py` | family-grouped k-fold and temporal (train ≤ g, test g+1) splits |
| `src/pokegen/ordinal.py` | CORN ordinal loss and distance-aware metrics |
| `src/pokegen/features.py` | frozen backbone embeddings + hand-crafted style statistics |
| `src/pokegen/probe.py` | linear probe evaluation on precomputed features |
| `src/pokegen/dataset.py` | `dataset.csv` → filtered table and torch `Dataset` |
| `src/pokegen/report.py` | PNG figures from run folders, Japanese labels (dataviz reference palette, light) |
| `src/pokegen/dashboard.py` | single-file HTML summary: pipeline diagram, scores, confusion, example hits/misses, learning curves, comparison, glossary |
| `src/pokegen/train.py` | fine-tuning (CORN or CE) with family-grouped outer folds and an inner family-grouped val split for checkpoint selection |
| `tests/fixtures/` | hand-written minimal HTML mirroring the zukan markup |

## Hard rules

1. **The repo will be public: never commit artwork or anything derived from it.** That
   covers images, thumbnails, scraped HTML, features, predictions, trained weights, and
   figures/HTML that show artwork (dashboard, patch maps, ablation samples). Artwork is
   © Pokémon / Nintendo / Creatures / GAME FREAK. `.gitignore` blocks `data/`, `runs/`,
   image/array/weight/HTML extensions; `tests/test_public_safety.py` fails if any become
   stageable. Never `git add -f` around it. Artwork-free charts go in `docs/public/`
   only. Test fixtures are hand-written minimal markup with placeholder URLs.
2. **Crawl politely.** Keep `--interval` ≥ 1.0 s, single connection, resume from
   `manifest.csv` instead of re-downloading. Run a `--limit` smoke test before any full crawl.
3. **No leakage across evolution families.** Every train/test split must group by
   `family_id`. A random split is a bug, even for a quick experiment. If you add a new
   split, add a test asserting no family appears on both sides.
4. **Report ordinal metrics.** Always report `mae` and `qwk` alongside `accuracy`
   (`pokegen.ordinal.ordinal_metrics`). Accuracy alone hides how far off a guess is.
5. **State the label definition** (`species_gen` or `design_gen`, base forms only or not)
   in every result you write down. The default is `species_gen`, base forms only.
6. **Pure design only: no text-derived knowledge.** The question is whether the
   *design* reveals the generation. Do not use models trained with text supervision
   (CLIP, SigLIP, OpenCLIP, BLIP, VLMs, captioned data) or any metadata as input (dex
   number, page id, name, type, file order). Allowed: image-only self-supervised models
   (DINOv2, DINO, MAE, …), models trained from scratch here, and hand-crafted image
   statistics. ImageNet-supervised backbones are a grey zone (class labels, no captions);
   ask before using one. CLIP results below are kept only as an excluded reference.

## Task framing (decided 2026-11-05)

- The task is **9-class multi-class classification from pixels**: image → generation 1–9.
- The main formulation is plain multi-class (softmax / multinomial LR, cross-entropy).
  Lead with accuracy and the confusion matrix; MAE / QWK go alongside (rule 4).
- CORN (ordinal) stays as a comparison, not as the default framing.
- Frozen DINOv2 features are allowed (image-only self-supervised). Training from scratch
  is not required.
- **Input = reframed artwork** (decided 2026-11-05): crop to the body's bounding box and
  centre it with the longer side at 90 % of the canvas (`features.reframe`, default in
  `pokegen-features`, `pokegen-train`, `pokegen-analysis`). The official canvas
  composition carries some generation signal, which is not design. Reframed feature files
  carry `__reframed` in their names; files without it are the original canvas (history).
- **Main model**: DINOv2-B CLS+mean, reframed, linear probe with nested C
  (`runs/probe-dinov2-b-reframed`): acc 0.420 ± 0.010, within±1 0.65, MAE 1.44, QWK 0.61.
  DINOv2-S reframed is close (acc 0.402, MAE 1.38, QWK 0.65); B leads on accuracy, which
  is the headline metric.

## Dataset files (`data/raw/`)

| File | Content |
|---|---|
| `manifest.csv` | one row per page: `page_id, dex_no, form_index, name, subname, family_id, stage, species_gen, design_gen, image_url, image_path` |
| `evolution_edges.csv` | raw edges as rendered on each page (`source_page_id` kept for debugging) |
| `evolutions.csv` | deduplicated `from_page_id → to_page_id` edges with `ambiguous` and `source` (`zukan` / `override`) |
| `dataset.csv` | **use this one.** manifest + `pre_evolution`, `evolves_to` (`;`-separated page ids), `pre_evolution_species_gen`, `evo_status`, `stage` (recomputed from corrected edges) |
| `images/<page_id>.png` | main artwork |

`evo_status`: `line` (has a pre-evolution or evolution), `single` (species never evolves,
`stage` = 1), `form_only` (Mega / Gigantamax / battle form outside the tree, `stage` empty).

Snapshot crawled 2026-11-04: 1,321 pages (1,025 species + 296 forms), 555 page-level edges.
`pokegen-verify` passes: generations and all 484 species-level edges match PokeAPI.

When the crawl is redone, run `pokegen-verify`. An override that no longer matches the
site makes `--finalize-only` raise; re-check it by hand rather than deleting it.

## Domain notes (non-obvious)

- All base-form images are 570×570 RGBA PNGs in every generation, so canvas size and
  colour mode carry no generation signal. File size differs by generation (median 119–190
  KB) but is never an input.
- Detail pages: `/detail/0025` is the base form, `/detail/0025-1` etc. are alternate forms.
  Base forms can still have a subname (e.g. Deoxys "ノーマルフォルム").
- `family_id` = smallest dex number on the page's evolution tree. Families can span
  generations (Pichu g2 → Pikachu g1, Eevee's evolutions g1/2/4/6/…). This makes
  stratification approximate; that is expected.
- The evolution tree markup lists members per stage but not who evolves into whom.
  `evolution.tree_edges` infers edges: a single-member stage is everyone's parent, equal
  counts pair by position (Wurmple). Anything else is emitted with `ambiguous=True` and
  must be resolved in `overrides/evolutions.csv` (Mr. Rime, Hydrapple were the only cases).
- The zukan tree only shows Vivillon's Meadow pattern; the other 19 patterns get their
  Spewpa edge from overrides.
- Edges point at form pages where the site does (Pikachu → `0026` and `0026-1`).
- Mega Evolutions carry the form in `name` ("メガフシギバナ") with an empty `subname`;
  regional forms and Gigantamax use `subname`.
- `design_gen` is `None` when undecidable from the subname. Mega Evolutions are
  deliberately undecided: they come from gen 6–7 *and* from Legends: Z-A (2025).
- The zukan artwork is a uniformly redrawn modern style even for gen 1, unlike the
  original watercolor art used in some prior work. Rendering style is therefore a weaker
  shortcut than it would be with original art, but verify this with `handcrafted.npz`
  before relying on it.
- `GEN_LAST_DEX` ends at 1025. If a new generation ships, `species_gen` raises on purpose;
  update the table instead of silently clamping.

## Working style

- Prefer small, verifiable experiments. Record every result with: command, git SHA, label
  definition, split, seed, metrics. Put write-ups in `notes/` (create it when needed).
- When a result looks too good, suspect leakage or a shortcut (image size, background,
  padding, file format) before celebrating.
- Do not tune hyperparameters on the temporal test generation, nor on the outer test fold
  (`train.py` selects epochs on an inner validation split; keep it that way).
- Augmentations must not alter colour (no hue/saturation jitter): palette is a studied signal.

## Baselines (2026-11-04, species_gen, base forms, family 5-fold, n=1025)

| Features | acc | within±1 | MAE | QWK |
|---|---|---|---|---|
| chance (majority class) | ~0.15 | – | – | – |
| handcrafted (6 dims) + LR | 0.24 | 0.43 | 2.29 | 0.38 |
| DINOv2 ViT-S/14 frozen + LR (518 px) | 0.35 | 0.61 | 1.57 | 0.58 |
| DINOv2 ViT-S/14 fine-tuned, CORN (224 px, 15 ep) | 0.28 | 0.55 | 1.58 | 0.59 |
| DINOv2 ViT-S/14 fine-tuned, CE (224 px, 15 ep) | 0.32 | 0.55 | 1.67 | 0.59 |

Fine-tuning does not beat the frozen probe yet: train loss → ~0.1 while val loss plateaus
by epoch 3–5 (overfitting), and per-fold QWK ranges 0.36–0.72 (205 test images per fold).
CORN pulls predictions toward the middle (gen 5); CE keeps the extremes sharper.
Runs: `runs/corn-species-base`, `runs/ce-species-base` (uncommitted code, seed 0).
Their `history.csv` was rebuilt from logs, where `train_loss` is the *last batch* of each
epoch, not the epoch mean that newer runs record.

Validation loss and validation MAE disagree: MAE keeps improving for several epochs after
the val-loss minimum, so selecting checkpoints by val loss likely stops too early.

## Results v2 (2026-11-04, same setup; mean ± std over seeds)

Probe: `pokegen-probe --seeds 5` (5 repeats of family 5-fold, LR with C=0.5 *not tuned*),
JSON in `data/results/`. Fine-tune: `pokegen-train --select-by val_mae --seed {0,1,2}`.

| Model | acc | within±1 | MAE | QWK |
|---|---|---|---|---|
| probe handcrafted | 0.25 | 0.43 | 2.28 ± 0.01 | 0.37 ± 0.01 |
| probe DINOv2-S CLS | 0.35 | 0.62 | 1.56 ± 0.03 | 0.60 ± 0.01 |
| probe DINOv2-S CLS+mean | 0.42 | 0.67 | 1.32 ± 0.02 | 0.68 ± 0.01 |
| probe DINOv2-B CLS | 0.32 | 0.57 | 1.78 ± 0.03 | 0.50 ± 0.01 |
| probe DINOv2-B CLS+mean | 0.45 | 0.68 | 1.30 ± 0.04 | 0.67 ± 0.02 |
| ~~probe CLIP-B/16 CLS~~ (excluded: text-supervised) | 0.40 | 0.65 | 1.34 ± 0.01 | 0.69 ± 0.01 |
| ~~probe CLIP-B/16 CLS+mean~~ (excluded) | 0.41 | 0.66 | 1.32 ± 0.02 | 0.69 ± 0.01 |
| fine-tune DINOv2-S CLS, CE, MAE-select | 0.36 | 0.61 | 1.47 ± 0.08 | 0.63 ± 0.03 |
| fine-tune DINOv2-S CLS, CORN, MAE-select | 0.33 | 0.61 | 1.43 ± 0.09 | 0.67 ± 0.04 |

- Pooling matters more than anything else tried: adding mean patch tokens lifts DINOv2
  QWK by ~0.08–0.17. CLS alone under-represents the generation signal.
- MAE-based checkpoint selection helps (paired seed 0: CE QWK 0.585 → 0.636, CORN
  0.591 → 0.621); selected epochs moved from 3–5 to mostly 8–13.
- Fine-tuning (CLS pooling, 224 px) still does not beat the best frozen probes, and its
  seed std (~0.03–0.04 QWK) is 3–4× the probe's.
- CLIP is on par with the best DINOv2 probe, but it is **excluded** (rule 6): it saw
  captions and may know "generation" from text. Best allowed model: DINOv2 CLS+mean probe.
- Re-run with nested C selection (`--C auto`, inner family-grouped 3-fold on the
  training fold, grid 0.003–1, JSON `data/results/probe-autoC_*.json`): every probe moved by
  ≤ 0.015 QWK, so the ranking above is not an artefact of the fixed C=0.5. Chosen C differs
  by feature set (handcrafted ≈ 1, CLIP CLS ≈ 0.01–0.03, DINOv2 CLS+mean ≈ 0.1–0.3).
  `--C auto` runs outside the macOS sandbox (joblib needs POSIX semaphores).
- Fine-tuning with CLS+mean pooling (`--pool clsmean`, runs `*-mae-clsmean-s{0,1,2}`)
  did **not** help: CE QWK 0.633 → 0.635, CORN 0.666 → 0.651; paired per-seed deltas
  have mixed signs (CORN: +0.055, −0.040, −0.060), i.e. within noise. Pooling matters for
  a frozen backbone, not once the backbone is trained. Full fine-tuning at 224 px stays
  below the best frozen probes (QWK ~0.64–0.67 vs 0.68–0.70, MAE ~1.43–1.47 vs 1.31–1.34)
  with 3–4× their seed spread. Treat the frozen probe as the main model for now.

Temporal probe (DINOv2): in 6 of 7 steps the share of g+1 images predicted as the newest
seen generation is well above that generation's training share (e.g. g5→g6: 0.65 vs 0.24).
That is a hint of directional drift, not yet a result: it has not been checked against
class-prior effects.

## Analysis v1 (2026-11-05, main model: DINOv2-B CLS+mean probe, base forms)

`uv run pokegen-analysis {ablation,patchmap,typical,stats}` → `runs/analysis/`
(ablation needs to run outside the sandbox). Accuracy, mean of 5 family-5-fold repeats:

| Input shown to the model | acc | MAE |
|---|---|---|
| original | 0.446 | 1.31 |
| grayscale (no colour) | 0.435 | 1.34 |
| silhouette only | 0.320 | 1.65 |
| line art only (edges) | 0.305 | 1.82 |
| blur r=10 (no fine detail) | 0.286 | 1.98 |
| silhouette + shuffled colours | 0.247 | 2.01 |
| reframed (body cropped, longer side = 90 % of canvas, centred) | 0.422 | 1.45 |
| reframed silhouette | 0.284 | 1.79 |

- Colour is nearly irrelevant (−1 pt). Silhouette alone reaches 0.32 (chance 0.15), about 60 %
  of the gain over chance; interior lines/shading supply the rest.
- The shuffle variant is **not** a valid colour test: the pixel noise is out of distribution
  for DINOv2 and scores below silhouette-only.
- Patch maps (exact linear decomposition of the mean-patch half): evidence is spread over
  the whole body, not localised to a part. Over all images the patch half carries ~63 % of
  the |logit| for the true class, the CLS half the rest.
- t-SNE: no clean generation clusters; generation is a weak direction inside a space
  organised by other factors (body plan, likely).
- Interpretable stats vs generation are weak (|ρ| ≤ 0.28): newer = smaller in frame,
  darker, more colours. "Smaller in frame" may be an artwork-composition convention, not design.
- Framing test (`reframed*` variants): normalising body size/position costs 2.4 pts
  (0.446 → 0.422, seed std ≈ 0.01) and 3.6 pts for silhouettes (0.320 → 0.284). So the
  official canvas composition leaks a little generation signal; most of it is design.
  For "pure design" claims, quote the reframed numbers.

## Analysis v2 (2026-11-05, reframed input, main model DINOv2-B CLS+mean, nested C)

Outputs in `runs/analysis/` (v1 on the original canvas kept in `runs/analysis_original_frame/`).
Every variant starts from the reframed image. Accuracy, mean of 5 family-5-fold repeats:

| Input | acc | MAE |
|---|---|---|
| reframed (main input) | 0.420 | 1.44 |
| original canvas (framing info back) | 0.443 | 1.30 |
| grayscale | 0.424 | 1.43 |
| silhouette only | 0.284 | 1.79 |
| blur r=10 | 0.265 | 2.11 |
| line art only | 0.263 | 2.02 |
| silhouette + shuffled colours (invalid colour test) | 0.213 | 2.11 |

- Design alone: 0.42 vs chance 0.15. Framing adds ~2 pts.
- Colour: no measurable contribution. Outline: about half of the gain over chance.
  Interior lines/shading: the other half.
- Stats on reframed images: newer = darker (ρ −0.25), more colours (+0.14), more saturation
  spread (+0.18); all weak.

## Current results (2026-12-08; alpha-preserving reframing)

The earlier DINOv2 tables are historical runs with the old reframing implementation.
Do not mix their scores or cached features with this rerun. The current article and
`README.md` report these DINOv3 results. Frozen probes use five repetitions of
family-grouped five-fold CV, with family-grouped nested selection of `C` by MAE.

| Features / model | Input | Accuracy | within ±1 | MAE |
|---|---|---:|---:|---:|
| Handcrafted | 256 px statistics | 24.9% | 40.5% | 2.40 |
| DINOv3 ViT-B CLS | 512 px | 41.7% | 66.7% | 1.38 |
| DINOv3 ViT-B CLS + mean patch | 256 px | 37.3% | 64.0% | 1.46 |
| DINOv3 ViT-B CLS + mean patch | 512 px | 44.2% | 68.8% | 1.31 |
| DINOv3 ConvNeXt-B | 224 px | 23.2% | 46.3% | 2.20 |
| DINOv3 ConvNeXt-B | 512 px | 26.1% | 51.0% | 2.02 |

At 256 px on the same single seed-0 split, frozen ViT-B scored 36.8% accuracy,
64.5% within ±1 and 1.44 MAE; five-epoch fine-tuning scored 38.4%, 63.4% and
1.42. The fine-tuning result is one split, not five repeated splits. See `README.md`
for the ablation table and repository-relative reproduction commands.
