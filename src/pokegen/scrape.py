"""Crawl zukan.pokemon.co.jp detail pages and download the main artwork.

The site has no public JSON API for detail pages, but they are server-rendered:

- /detail/0025, /detail/0026-1 ...   one page per form ("-N" = alternate form)
- `.nav__detail .is-next a`          link to the next page; following it visits every form
- `.img__mv__detail img`             main artwork
- `.ttl__detail .no / .name / .subname`
- `ul.list__detail-evolutions`       evolution tree (see pokegen.evolution)

Outputs (under --out):
- manifest.csv        one row per page, written incrementally (resumable)
- evolution_edges.csv raw edges as seen on each page, written incrementally
- dataset.csv         manifest + pre_evolution / evolves_to / evo_status (built at the end)
- evolutions.csv      deduplicated edges with overrides/evolutions.csv applied

Images are copyrighted (© Pokémon / Nintendo / Creatures / GAME FREAK). They are stored
under data/ which is git-ignored and must never be committed or redistributed.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
import pandas as pd
from bs4 import BeautifulSoup

from pokegen.evolution import Edge, build_tables, parse_trees, stage_of, tree_edges
from pokegen.labels import design_gen, species_gen

BASE_URL = "https://zukan.pokemon.co.jp/detail/"
USER_AGENT = "pokegen-research/0.1 (personal non-commercial research; low-rate crawler)"
EDGE_FIELDS = ["source_page_id", "from_page_id", "to_page_id", "ambiguous"]
OVERRIDES = Path(__file__).resolve().parents[2] / "overrides" / "evolutions.csv"


@dataclass
class Entry:
    page_id: str  # "0026-1"
    dex_no: int
    form_index: int  # 0 = base form
    name: str
    subname: str
    family_id: int  # smallest dex number on the evolution tree
    stage: int | None  # 1 = basic, 2, 3; None if not on its own tree (e.g. Gigantamax)
    species_gen: int
    design_gen: int | None
    image_url: str
    image_path: str


def parse_detail(page_id: str, html: str) -> tuple[Entry, list[Edge], str | None]:
    soup = BeautifulSoup(html, "html.parser")
    header = soup.select_one(".ttl__detail")
    if header is None:
        raise ValueError(f"{page_id}: detail header not found (layout changed?)")
    dex_no = int(header.select_one(".no").get_text().removeprefix("No."))
    name = header.select_one(".name").get_text(strip=True)
    subname_el = header.select_one(".subname")
    subname = subname_el.get_text(strip=True) if subname_el else ""
    form_index = int(page_id.split("-")[1]) if "-" in page_id else 0

    trees = parse_trees(soup)
    family = {dex_no} | {int(pid[:4]) for stages in trees for m in stages for pid in m}
    edges = [e for stages in trees for e in tree_edges(stages)]

    img = soup.select_one(".img__mv__detail img")
    if img is None:
        raise ValueError(f"{page_id}: main image not found")
    image_url = img["src"]

    next_link = soup.select_one(".nav__detail .is-next a")
    next_id = next_link["href"] if next_link else None

    entry = Entry(
        page_id=page_id,
        dex_no=dex_no,
        form_index=form_index,
        name=name,
        subname=subname,
        family_id=min(family),
        stage=stage_of(page_id, trees),
        species_gen=species_gen(dex_no),
        design_gen=design_gen(dex_no, subname, is_base_form=form_index == 0),
        image_url=image_url,
        image_path=f"images/{page_id}{Path(image_url).suffix}",
    )
    return entry, edges, next_id


def _open_csv(path: Path, fields: list[str]) -> tuple[csv.DictWriter, object]:
    new = not path.exists() or path.stat().st_size == 0
    f = path.open("a", newline="")
    writer = csv.DictWriter(f, fieldnames=fields)
    if new:
        writer.writeheader()
    return writer, f


def crawl(out_dir: Path, start: str | None, limit: int | None, interval: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "images").mkdir(exist_ok=True)
    manifest = out_dir / "manifest.csv"

    done: list[str] = []
    if manifest.exists():
        with manifest.open() as f:
            done = [row["page_id"] for row in csv.DictReader(f)]
    done_set = set(done)
    # Resume from the last finished page: re-fetching it yields its "next" link.
    page_id: str | None = start or (done[-1] if done else "0001")

    m_writer, m_file = _open_csv(manifest, list(Entry.__dataclass_fields__))
    e_writer, e_file = _open_csv(out_dir / "evolution_edges.csv", EDGE_FIELDS)
    try:
        with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30) as client:
            count = 0
            while page_id and (limit is None or count < limit):
                resp = client.get(BASE_URL + page_id)
                resp.raise_for_status()
                entry, edges, next_id = parse_detail(page_id, resp.text)
                time.sleep(interval)

                if page_id not in done_set:
                    image_file = out_dir / entry.image_path
                    if not image_file.exists():
                        img = client.get(entry.image_url)
                        img.raise_for_status()
                        image_file.write_bytes(img.content)
                        time.sleep(interval)
                    for e in edges:
                        e_writer.writerow({"source_page_id": page_id, **asdict(e)})
                    m_writer.writerow(asdict(entry))
                    m_file.flush()
                    e_file.flush()
                    done_set.add(page_id)
                    print(
                        f"{page_id}\t{entry.name}\t{entry.subname}\t"
                        f"gen={entry.species_gen}\tstage={entry.stage}",
                        flush=True,
                    )

                page_id = next_id
                count += 1
    finally:
        m_file.close()
        e_file.close()

    finalize(out_dir)


def finalize(out_dir: Path) -> None:
    manifest = pd.read_csv(out_dir / "manifest.csv", dtype={"page_id": str})
    edges = pd.read_csv(
        out_dir / "evolution_edges.csv",
        dtype={"source_page_id": str, "from_page_id": str, "to_page_id": str},
    )
    overrides = pd.read_csv(OVERRIDES, dtype=str) if OVERRIDES.exists() else None
    dataset, dedup = build_tables(manifest, edges, overrides)
    dataset.to_csv(out_dir / "dataset.csv", index=False)
    dedup.to_csv(out_dir / "evolutions.csv", index=False)
    print(
        f"pages={len(dataset)} edges={len(dedup)} ambiguous_edges={int(dedup['ambiguous'].sum())}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--start", default=None, help="page id; default resumes or starts at 0001")
    parser.add_argument("--limit", type=int, default=None, help="max pages (for smoke tests)")
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between requests")
    parser.add_argument("--finalize-only", action="store_true", help="rebuild dataset.csv only")
    args = parser.parse_args()
    if args.finalize_only:
        finalize(args.out)
    else:
        crawl(args.out, args.start, args.limit, args.interval)


if __name__ == "__main__":
    main()
