"""Evolution edges from the zukan evolution tree.

Each detail page renders its family as one or more `ul.list__detail-evolutions` blocks.
Inside a block, `ul.is-stage.is-1st / is-2nd / is-3rd` list the members of each stage, and
the class `evolutionsType__A-B-C` gives the member count per stage. The markup does not
say who evolves into whom, so edges are reconstructed:

- previous stage has one member  -> it is the parent of every member of the next stage
- both stages have the same count -> members pair up by position
  (Wurmple: Silcoon -> Beautifly, Cascoon -> Dustox)
- anything else                   -> every pair is emitted with ambiguous=True
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

import pandas as pd
from bs4 import BeautifulSoup, Tag

ITEM_ID_RE = re.compile(r"^item__(\d{4}(?:-\d+)?)$")
STAGES = ("is-1st", "is-2nd", "is-3rd")


@dataclass(frozen=True)
class Edge:
    from_page_id: str
    to_page_id: str
    ambiguous: bool


def _members(stage_ul: Tag) -> list[str]:
    ids = []
    for li in stage_ul.find_all("li", recursive=False):
        for cls in li.get("class", []):
            if m := ITEM_ID_RE.match(cls):
                ids.append(m.group(1))
    return ids


def parse_trees(soup: BeautifulSoup) -> list[list[list[str]]]:
    """Return one tree per block; a tree is a list of stages, a stage is a list of page ids."""
    trees = []
    for block in soup.select("ul.list__detail-evolutions"):
        stages = []
        for stage in STAGES:
            ul = block.select_one(f"ul.list__detail-types.is-stage.{stage}")
            if ul is None:
                break
            stages.append(_members(ul))
        if stages:
            trees.append(stages)
    return trees


def tree_edges(stages: list[list[str]]) -> list[Edge]:
    edges = []
    for prev, nxt in zip(stages, stages[1:], strict=False):
        if len(prev) == 1:
            edges += [Edge(prev[0], c, False) for c in nxt]
        elif len(prev) == len(nxt):
            edges += [Edge(p, c, False) for p, c in zip(prev, nxt, strict=True)]
        else:
            edges += [Edge(p, c, True) for p in prev for c in nxt]
    return edges


def stage_of(page_id: str, trees: list[list[list[str]]]) -> int | None:
    for stages in trees:
        for i, members in enumerate(stages):
            if page_id in members:
                return i + 1
    return None


def build_tables(
    manifest: pd.DataFrame, edges: pd.DataFrame, overrides: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deduplicate raw edges, apply overrides and attach evolution columns to every page.

    An edge is ambiguous only if no page rendered it unambiguously.
    """
    edges = (
        edges.groupby(["from_page_id", "to_page_id"], as_index=False)["ambiguous"]
        .all()
        .assign(source="zukan")
    )
    if overrides is not None:
        edges = apply_overrides(edges, overrides)
    edges = edges.sort_values(["from_page_id", "to_page_id"]).reset_index(drop=True)
    known = set(manifest["page_id"])
    edges = edges[edges["from_page_id"].isin(known) & edges["to_page_id"].isin(known)]

    pre: dict[str, list[str]] = defaultdict(list)
    post: dict[str, list[str]] = defaultdict(list)
    for e in edges.itertuples():
        pre[e.to_page_id].append(e.from_page_id)
        post[e.from_page_id].append(e.to_page_id)

    def depth(p: str, seen: frozenset[str] = frozenset()) -> int:
        parents = [q for q in pre[p] if q not in seen]
        return 1 + max((depth(q, seen | {p}) for q in parents), default=0)

    def status(row: pd.Series) -> str:
        if pre[row.page_id] or post[row.page_id]:
            return "line"
        # No edges: either the species never evolves, or this page is a Mega /
        # Gigantamax / battle form that sits outside the evolution tree.
        return "single" if row.form_index == 0 else "form_only"

    gen = dict(zip(manifest["page_id"], manifest["species_gen"], strict=True))
    out = manifest.copy()
    out["pre_evolution"] = out["page_id"].map(lambda p: ";".join(pre[p]))
    out["evolves_to"] = out["page_id"].map(lambda p: ";".join(post[p]))
    # Handy for "does the evolution belong to a later generation?" analyses.
    out["pre_evolution_species_gen"] = out["page_id"].map(
        lambda p: ";".join(str(gen[q]) for q in pre[p])
    )
    out["evo_status"] = out.apply(status, axis=1)
    # Stage from the corrected edges; the tree position alone misses override-added pages.
    out["stage"] = [
        depth(p) if s == "line" else (1 if s == "single" else pd.NA)
        for p, s in zip(out["page_id"], out["evo_status"], strict=True)
    ]
    out["stage"] = out["stage"].astype("Int64")
    out["family_id"] = out["page_id"].map(family_ids(out["page_id"], edges))
    return out, edges.reset_index(drop=True)


def family_ids(page_ids: pd.Series, edges: pd.DataFrame) -> dict[str, int]:
    """Smallest dex number in each connected component of evolution edges + same-species links.

    The per-page tree is not enough: forms outside the tree (Eternal Flower Floette,
    Bloodmoon Ursaluna, Megas) would otherwise get a family of their own and leak across
    splits next to their base species.
    """
    parent = {p: p for p in page_ids}

    def find(p: str) -> str:
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    links = list(zip(edges["from_page_id"], edges["to_page_id"], strict=True))
    links += [(p, p[:4]) for p in page_ids if "-" in p and p[:4] in parent]
    for a, b in links:
        parent[find(a)] = find(b)

    root_min: dict[str, int] = {}
    for p in page_ids:
        r = find(p)
        root_min[r] = min(root_min.get(r, int(p[:4])), int(p[:4]))
    return {p: root_min[find(p)] for p in page_ids}


def apply_overrides(edges: pd.DataFrame, overrides: pd.DataFrame) -> pd.DataFrame:
    """Apply hand-verified corrections (overrides/evolutions.csv).

    add: insert an edge the zukan tree omits; remove: drop a wrong edge;
    confirm: keep an edge but clear its ambiguous flag.
    """
    key = list(zip(edges["from_page_id"], edges["to_page_id"], strict=True))
    for o in overrides.itertuples():
        pair = (o.from_page_id, o.to_page_id)
        present = pair in key
        if o.action == "add":
            if present:
                raise ValueError(f"override adds an edge that already exists: {pair}")
            edges = pd.concat(
                [
                    edges,
                    pd.DataFrame(
                        [
                            {
                                "from_page_id": pair[0],
                                "to_page_id": pair[1],
                                "ambiguous": False,
                                "source": "override",
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )
        elif not present:
            # Stale override: the site changed. Fail loudly instead of silently diverging.
            raise ValueError(f"override {o.action} targets a missing edge: {pair}")
        elif o.action == "remove":
            edges = edges[~((edges["from_page_id"] == pair[0]) & (edges["to_page_id"] == pair[1]))]
        elif o.action == "confirm":
            mask = (edges["from_page_id"] == pair[0]) & (edges["to_page_id"] == pair[1])
            edges.loc[mask, ["ambiguous", "source"]] = [False, "override"]
        else:
            raise ValueError(f"unknown override action: {o.action}")
        key = list(zip(edges["from_page_id"], edges["to_page_id"], strict=True))
    return edges
