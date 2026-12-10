"""Build one self-contained HTML page that explains the whole pipeline and its results.

    uv run pokegen-dashboard

The page embeds every chart and artwork thumbnail as data URIs, so it is a single local
file (runs/dashboard.html, git-ignored). It contains copyrighted artwork thumbnails:
open it locally, never publish or commit it.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from pokegen import report

# Main model and the comparison set, in display order (best guesses first).
DEFAULT_MAIN = "runs/probe-dinov2-b-reframed"
DEFAULT_COMPARE = [
    "runs/probe-dinov2-b-reframed",
    "runs/probe-dinov2-s-reframed",
    "runs/probe-handcrafted-reframed",
    "runs/probe-dinov2-b-clsmean",
    "runs/probe-dinov2-s-clsmean",
    "runs/probe-dinov2-s-cls",
    "runs/probe-handcrafted",
    "runs/ce-mae-clsmean-s0",
    "runs/ce-mae-clsmean-s1",
    "runs/ce-mae-clsmean-s2",
    "runs/corn-mae-clsmean-s0",
    "runs/corn-mae-clsmean-s1",
    "runs/corn-mae-clsmean-s2",
]
DEFAULT_CURVES = "runs/ce-mae-clsmean-s0"

CSS = """
:root {
  --surface: #fcfcfb; --card: #ffffff; --text: #0b0b0b; --text-2: #52514e;
  --line: #e4e3df; --accent: #2a78d6; --good: #0ca30c; --bad: #d03b3b;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--surface); color: var(--text);
  font: 15px/1.7 "Hiragino Sans", "Noto Sans JP", system-ui, sans-serif; }
main { max-width: 1100px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 26px; margin: 8px 0 4px; }
h3 { font-size: 17px; margin: 28px 0 6px; }
td, th { padding: 6px 8px; border-bottom: 1px solid var(--line); }
h2 { font-size: 20px; margin: 48px 0 8px; padding-top: 8px; border-top: 1px solid var(--line); }
.lead { color: var(--text-2); margin: 0 0 16px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 12px;
  padding: 16px; margin: 12px 0; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }
.tile .v { font-size: 30px; font-weight: 700; }
.tile .k { color: var(--text-2); font-size: 13px; }
img.chart { width: 100%; height: auto; display: block; }
.note { color: var(--text-2); font-size: 13px; }
.gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(118px, 1fr)); gap: 8px; }
.poke { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
  padding: 6px; text-align: center; font-size: 12px; }
.poke img { width: 100%; height: auto; }
.poke .name { font-weight: 600; }
.ok { color: var(--good); } .ng { color: var(--bad); }
dl.glossary dt { font-weight: 700; margin-top: 10px; }
dl.glossary dd { margin: 0 0 0 1em; color: var(--text-2); }
svg text { font-family: "Hiragino Sans", system-ui, sans-serif; }
"""

PIPELINE_SVG = """
<svg viewBox="0 0 1000 250" role="img" aria-label="処理の流れ" style="width:100%;height:auto">
  <defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7"
    orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#52514e"/></marker></defs>
  <g font-size="15" fill="#0b0b0b">
    <rect x="10" y="70" width="150" height="90" rx="12" fill="#fff" stroke="#e4e3df"/>
    <text x="85" y="104" text-anchor="middle" font-weight="700">図鑑の画像</text>
    <text x="85" y="126" text-anchor="middle" font-size="12" fill="#52514e">体を切り抜いて</text>
    <text x="85" y="144" text-anchor="middle" font-size="12" fill="#52514e">大きさ・位置をそろえる</text>

    <rect x="215" y="70" width="190" height="90" rx="12" fill="#cde2fb" stroke="#86b6ef"/>
    <text x="310" y="104" text-anchor="middle" font-weight="700">DINOv2（固定）</text>
    <text x="310" y="126" text-anchor="middle" font-size="12" fill="#52514e">画像だけで事前学習済み</text>
    <text x="310" y="144" text-anchor="middle" font-size="12" fill="#52514e">ここは学習しない</text>

    <rect x="460" y="70" width="180" height="90" rx="12" fill="#fff" stroke="#e4e3df"/>
    <text x="550" y="104" text-anchor="middle" font-weight="700">特徴ベクトル</text>
    <text x="550" y="126" text-anchor="middle" font-size="12" fill="#52514e">画像の特徴を表す</text>
    <text x="550" y="144" text-anchor="middle" font-size="12" fill="#52514e">{dim}個の数字</text>

    <rect x="695" y="70" width="150" height="90" rx="12" fill="#2a78d6"/>
    <text x="770" y="104" text-anchor="middle" font-weight="700" fill="#fff">線形分類</text>
    <text x="770" y="126" text-anchor="middle" font-size="12" fill="#fff">ここだけ学習</text>
    <text x="770" y="144" text-anchor="middle" font-size="12" fill="#fff">（ロジスティック回帰）</text>

    <rect x="895" y="70" width="95" height="90" rx="12" fill="#fff" stroke="#e4e3df"/>
    <text x="942" y="108" text-anchor="middle" font-weight="700">世代</text>
    <text x="942" y="132" text-anchor="middle" font-size="12" fill="#52514e">1〜9のどれか</text>
  </g>
  <g stroke="#52514e" stroke-width="2" marker-end="url(#arr)">
    <line x1="160" y1="115" x2="213" y2="115"/><line x1="405" y1="115" x2="458" y2="115"/>
    <line x1="640" y1="115" x2="693" y2="115"/><line x1="845" y1="115" x2="893" y2="115"/>
  </g>
  <text x="500" y="215" text-anchor="middle" font-size="13" fill="#52514e">
    ファインチューニングは、真ん中の DINOv2 も一緒に学習させる方式（今のところ固定のほうが良い）
  </text>
</svg>
"""


def img_tag(path: Path, alt: str) -> str:
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img class="chart" alt="{html.escape(alt)}" src="data:image/png;base64,{data}">'


def thumb(path: Path, size: int = 160) -> str:
    im = Image.open(path).convert("RGBA")
    im.thumbnail((size, size))
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    buf = io.BytesIO()
    Image.alpha_composite(bg, im).convert("RGB").save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def gallery(run: Path, data: Path, per_gen: int, hit: bool, seed: int = 0) -> str:
    label = report._label_column(run)
    p = pd.read_csv(run / "predictions.csv", dtype={"page_id": str})
    p = p[(p["pred"] == p[label]) == hit]
    rng = np.random.default_rng(seed)
    cards = []
    for gen, g in p.groupby(label):
        for r in g.iloc[rng.permutation(len(g))[:per_gen]].itertuples():
            name = r.name + (f"（{r.subname}）" if isinstance(r.subname, str) else "")
            verdict = (
                f'<span class="ok">正解 {gen}世代</span>'
                if hit
                else f'本当 {gen}世代 → <span class="ng">答え {r.pred}世代</span>'
            )
            cards.append(
                f'<div class="poke"><img alt="{html.escape(name)}" '
                f'src="{thumb(data / r.image_path)}"><div class="name">{html.escape(name)}</div>'
                f"<div>{verdict}</div></div>"
            )
    return '<div class="gallery">' + "".join(cards) + "</div>"


def feature_dim(main: Path) -> str:
    """Width of the main probe's feature vector, read from its features file."""
    config = json.loads((main / "config.json").read_text())
    path = Path("data/features") / config.get("features", "")
    return f"{np.load(path)['x'].shape[1]:,}" if path.is_file() else "数百〜千"


def tiles(main: Path) -> str:
    m = json.loads((main / "metrics.json").read_text())
    seeds = list(m.get("seeds", {0: m["pooled"]}).values())
    chance = report.chance_accuracy(main)

    def avg(k: str) -> float:
        return float(np.mean([s[k] for s in seeds]))

    items = [
        (f"{avg('accuracy'):.0%}", "正解率（9択）"),
        (f"{chance:.0%}", "比較: 一番多い世代を答え続けた場合"),
        (f"{avg('within_1'):.0%}", "±1世代以内に当たった割合"),
        (f"{avg('mae'):.2f}", "平均で何世代ずれたか"),
    ]
    return (
        '<div class="tiles">'
        + "".join(
            f'<div class="card tile"><div class="v">{v}</div><div class="k">{k}</div></div>'
            for v, k in items
        )
        + "</div>"
    )


def analysis_section(analysis: Path, data: Path) -> str:
    """Section 7 from `pokegen-analysis` outputs; each part is skipped if missing."""
    if not analysis.is_dir():
        return ""
    parts = ["<h2>7. 何を見て判断しているか</h2>"]
    findings = analysis / "findings.txt"
    if findings.exists():
        items = "".join(
            f"<li>{html.escape(x)}</li>" for x in findings.read_text().splitlines() if x.strip()
        )
        parts.append(f'<div class="card"><b>わかったこと</b><ul>{items}</ul></div>')
    if (analysis / "ablation.json").exists():
        res = json.loads((analysis / "ablation.json").read_text())
        base = float(np.mean([m["accuracy"] for m in next(iter(res.values()))]))
        rows = "".join(
            f"<tr><td>{html.escape(k)}</td><td>{np.mean([m['accuracy'] for m in v]):.0%}</td>"
            f"<td>{np.mean([m['accuracy'] for m in v]) - base:+.0%}</td></tr>"
            for k, v in res.items()
        )
        samples = "".join(
            f'<div class="poke"><img alt="{k}" src="{thumb(analysis / f"ablation_{k}.jpg")}">'
            f'<div class="name">{html.escape(label)}</div></div>'
            for k, label in [
                ("original", "元の画像"),
                ("grayscale", "白黒"),
                ("blur", "ぼかし"),
                ("shuffle", "シルエット＋色"),
                ("lineart", "線画"),
                ("silhouette", "シルエット"),
            ]
            if (analysis / f"ablation_{k}.jpg").exists()
        )
        parts.append(f"""<h3>7-1. 情報を消して試す</h3>
<p class="lead">画像から一種類の情報だけを消して、学習と採点をやり直した。正解率が大きく落ちるほど、
消した情報が判定に大事だったということ。</p>
<div class="gallery">{samples}</div>
<div class="card"><table style="width:100%;border-collapse:collapse">
<tr><th align="left">モデルに見せた画像</th><th align="left">正解率</th><th align="left">元の画像との差</th></tr>{rows}</table></div>""")
        if (analysis / "ablation.png").exists():
            parts.append(
                f'<div class="card">{img_tag(analysis / "ablation.png", "情報を消した実験")}</div>'
            )
    if (analysis / "patchmap.png").exists():
        parts.append(f"""<h3>7-2. 画像のどこが効いているか</h3>
<p class="lead">各世代でモデルが一番自信を持って当てたポケモン。右の図は、画像の小さな区画ごとに
「その世代らしさ」へ何点入れたかを、近似なしで計算したもの（赤＝押し上げ、青＝押し下げ）。</p>
<div class="card">{img_tag(analysis / "patchmap.png", "パッチ寄与マップ")}</div>
<p class="note">特徴の半分（パッチ平均側）だけの寄与。残り半分（CLS 側）は場所に分けられないので含まない。
色の濃さは画像ごとに調整しているので、画像同士の濃さは比べられない。</p>""")
    if (analysis / "typical.csv").exists():
        t = pd.read_csv(analysis / "typical.csv")
        cards = []
        for gen, g in t[t["kind"] == "typical"].groupby("species_gen"):
            for r in g.itertuples():
                cards.append(
                    f'<div class="poke"><img alt="{html.escape(r.name)}" src="{thumb(data / r.image_path)}">'
                    f'<div class="name">{html.escape(r.name)}</div><div>{gen}世代らしさ {r.p_true:.0%}</div></div>'
                )
        parts.append(f"""<h3>7-3. モデルが考える「いかにも○世代」</h3>
<p class="lead">各世代で、モデルが一番自信を持ってその世代だと答えたポケモン（学習に使っていない状態での答え）。</p>
<div class="gallery">{"".join(cards)}</div>""")
    if (analysis / "tsne.png").exists():
        parts.append(f"""<h3>7-4. 特徴空間の地図</h3>
<p class="lead">DINOv2 の特徴を2次元に縮めた地図。近い点ほどモデルにとって似た見た目。青い点がその世代。
世代ごとにまとまっていれば、見た目に世代の傾向があるということ。</p>
<div class="card">{img_tag(analysis / "tsne.png", "t-SNE")}</div>""")
    if (analysis / "stats.png").exists():
        parts.append(f"""<h3>7-5. わかりやすい指標との関係</h3>
<p class="lead">青は本当の世代ごとの平均、オレンジはモデルが答えた世代ごとの平均。オレンジが青と同じ
傾きなら、モデルもその傾向を使っている可能性がある。</p>
<div class="card">{img_tag(analysis / "stats.png", "画像の指標")}</div>""")
    return "\n".join(parts)


def build(
    main: Path,
    compare: list[Path],
    curves: Path | None,
    data: Path,
    out: Path,
    analysis: Path = Path("runs/analysis"),
) -> None:
    report.style()
    fig_dir = out.parent / "dashboard_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    groups = report.collect(compare)
    comp = report.comparison(groups, fig_dir / "comparison.png", report.chance_accuracy(main))
    conf = report.confusion(main, fig_dir)
    pergen = report.per_generation(main, fig_dir)
    curve_html = ""
    if curves and (curves / "history.csv").exists():
        curve_dir = fig_dir / "curves"
        curve_dir.mkdir(exist_ok=True)
        curve_html = f"""
<h2>5. ファインチューニングの学習のようす</h2>
<p class="lead">DINOv2 ごと学習させた場合。青（訓練）はどんどん下がるのに、オレンジ（検証）は途中から
下がらない。これが<b>過学習</b>で、覚えたデータには強いけど初めて見るポケモンには強くならない状態。</p>
<div class="card">{img_tag(report.learning_curves(curves, curve_dir), "学習曲線")}</div>
<p class="note">点線が採用したエポック（検証データの平均ズレが一番小さかった周回）。グレーの帯は
最初に分類部分だけを学習している期間。</p>"""

    page = f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ポケモン世代推定</title><style>{CSS}</style></head>
<body><main>
<h1>ポケモン世代推定 — 学習結果まとめ</h1>
<p class="lead">ポケモンずかんの画像<b>だけ</b>を見て、そのポケモンが何世代で登場したか（1〜9）を当てる
9択の分類。図鑑番号や名前、文章の知識は一切使っていない。</p>

<h2>1. どうやって当てているか</h2>
<div class="card">{PIPELINE_SVG.replace("{dim}", feature_dim(main))}</div>
<p class="note">最初に体のまわりで切り抜いて、どのポケモンも同じ大きさ・中央に置き直す。公式画像の構図
（体をどれくらいの大きさで描くか）にも世代のクセが少しあるので、デザインだけで判断させるため。<br>
「固定特徴モデル」= 上の図の方式。DINOv2 という画像の専門家モデルはそのまま使い（固定）、
最後の分類部分だけを学習する。少ないデータ（1,025匹）でも安定するので、今の本命。</p>

<h2>2. 本命モデルの成績</h2>
<p class="lead">{html.escape(report.display_name(main.name))}。進化の系統ごとに5つに分けて
「学習に使っていない系統」で採点し、それを分け方を変えて5回繰り返した平均。</p>
{tiles(main)}

<h2>3. どの世代をどの世代と間違えるか</h2>
<div class="card">{img_tag(conf, "混同行列")}</div>
<p class="note">分け方1回分（seed 0）の結果。行が本当の世代、列がモデルの答え。対角線（左上→右下）が正解。対角線の近くに
集まっているほど「間違えても近い世代」を答えている。</p>
<div class="card">{img_tag(pergen, "世代ごとの成績")}</div>

<h2>4. 実際の例</h2>
<p class="lead">当たった例（世代ごとに3匹）</p>
{gallery(main, data, 3, hit=True)}
<p class="lead" style="margin-top:24px">外れた例（世代ごとに3匹）</p>
{gallery(main, data, 3, hit=False)}
{curve_html}

<h2>6. モデルの比較</h2>
<p class="lead">点は1回ごとの試行、大きい点が平均。横に広がっているほど結果が不安定。</p>
<div class="card">{img_tag(comp, "モデル比較")}</div>

{analysis_section(analysis, data)}

<h2>用語</h2>
<dl class="glossary">
<dt>DINOv2</dt><dd>Meta が画像だけ（文章もラベルもなし）で学習した画像モデル。画像を数字の並びに変換する。</dd>
<dt>固定 / ファインチューニング</dt><dd>固定は DINOv2 を変えずに使う方式。ファインチューニングは DINOv2 も
このデータに合わせて学習し直す方式。</dd>
<dt>CLS / パッチ平均</dt><dd>DINOv2 から特徴を取り出す場所。CLS は画像全体の要約、パッチ平均は画像を
小さく区切った各部分の平均。両方つなげると成績が上がった。</dd>
<dt>正解率</dt><dd>9択で世代がぴったり当たった割合。</dd>
<dt>平均ズレ（MAE）</dt><dd>答えが本当の世代から平均で何世代ずれたか。1世代違いと8世代違いを区別できる。</dd>
<dt>CE / CORN</dt><dd>学習のときの採点方法。CE は普通の9択。CORN は世代の順番（1&lt;2&lt;…&lt;9）を
使う方式で、比較用に残している。</dd>
<dt>進化系統で分ける</dt><dd>リザードが学習側でリザードンが採点側、のような「親戚でカンニング」を
防ぐため、同じ進化系統は必ず同じ側に入れている。</dd>
</dl>
<p class="note">画像 © Pokémon / Nintendo / Creatures / GAME FREAK。このページは手元での確認用で、
公開・共有しないこと。</p>
</main></body></html>"""
    out.write_text(page)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--main", type=Path, default=Path(DEFAULT_MAIN))
    parser.add_argument(
        "--compare", type=Path, nargs="+", default=[Path(p) for p in DEFAULT_COMPARE]
    )
    parser.add_argument("--curves", type=Path, default=Path(DEFAULT_CURVES))
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("runs/dashboard.html"))
    args = parser.parse_args()
    compare = [p for p in args.compare if (p / "metrics.json").exists()]
    build(args.main, compare, args.curves, args.data, args.out)
    print(f"dashboard: {args.out}")


if __name__ == "__main__":
    main()
