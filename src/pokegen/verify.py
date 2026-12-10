"""Cross-check the built dataset against PokeAPI's species table.

PokeAPI (https://pokeapi.co) publishes `pokemon_species.csv` with `generation_id` and
`evolves_from_species_id`. It is species-level only, so this checks generations and
species-level evolution edges; form-level edges (regional forms, patterns) are covered
by the "species evolves but this page has no edge" listing, which needs a human eye.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx
import pandas as pd

POKEAPI_SPECIES_CSV = (
    "https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv/pokemon_species.csv"
)


def load_species(cache: Path) -> pd.DataFrame:
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        resp = httpx.get(POKEAPI_SPECIES_CSV, timeout=60)
        resp.raise_for_status()
        cache.write_bytes(resp.content)
    return pd.read_csv(cache).set_index("id")


def check(dataset: pd.DataFrame, edges: pd.DataFrame, species: pd.DataFrame) -> list[str]:
    problems = []
    base = dataset[dataset["form_index"] == 0].set_index("dex_no")
    name = base["name"].to_dict()

    for dex, row in base.iterrows():
        api_gen = species.loc[dex, "generation_id"]
        if row["species_gen"] != api_gen:
            problems.append(
                f"generation: {dex} {name[dex]} ours={row['species_gen']} api={api_gen}"
            )

    api = {
        (int(r.evolves_from_species_id), int(r.Index))
        for r in species.itertuples()
        if pd.notna(r.evolves_from_species_id)
    }
    pairs = zip(edges["from_page_id"], edges["to_page_id"], strict=True)
    ours = {(int(a[:4]), int(b[:4])) for a, b in pairs}
    for a, b in sorted(api - ours):
        problems.append(f"missing edge: {a} {name.get(a)} -> {b} {name.get(b)}")
    for a, b in sorted(ours - api):
        problems.append(f"extra edge: {a} {name.get(a)} -> {b} {name.get(b)}")
    for e in edges[edges["ambiguous"]].itertuples():
        problems.append(f"unresolved ambiguous edge: {e.from_page_id} -> {e.to_page_id}")
    return problems


def unexplained_forms(dataset: pd.DataFrame, species: pd.DataFrame) -> pd.DataFrame:
    """Pages whose species has a pre-evolution but the page itself has none.

    Expected hits are battle forms, Mega / Gigantamax, and forms that cannot be obtained
    by evolving (e.g. Eternal Flower Floette, Bloodmoon Ursaluna). Anything else is a gap.
    """
    has_parent = dataset["dex_no"].map(species["evolves_from_species_id"].notna())
    no_pre = dataset["pre_evolution"].fillna("") == ""
    return dataset.loc[has_parent & no_pre, ["page_id", "name", "subname", "evo_status"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--cache", type=Path, default=Path("data/external/pokemon_species.csv"))
    args = parser.parse_args()

    dataset = pd.read_csv(args.data / "dataset.csv", dtype={"page_id": str})
    edges = pd.read_csv(
        args.data / "evolutions.csv", dtype={"from_page_id": str, "to_page_id": str}
    )
    species = load_species(args.cache)

    problems = check(dataset, edges, species)
    print(
        f"page-level edges: {len(edges)} (ours); "
        f"species-level edges: {species['evolves_from_species_id'].notna().sum()} (PokeAPI)"
    )
    print("\n".join(problems) if problems else "OK: generations and species-level edges match")
    print("\nPages whose species evolves from something but have no pre-evolution:")
    print(unexplained_forms(dataset, species).to_string(index=False))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
