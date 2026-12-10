from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from pokegen.evolution import apply_overrides, build_tables, tree_edges
from pokegen.labels import design_gen, species_gen
from pokegen.ordinal import corn_loss, corn_predict
from pokegen.scrape import parse_detail
from pokegen.split import family_kfold, temporal_split

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize(
    ("dex", "gen"), [(1, 1), (151, 1), (152, 2), (386, 3), (809, 7), (810, 8), (1025, 9)]
)
def test_species_gen_boundaries(dex, gen):
    assert species_gen(dex) == gen


def test_species_gen_rejects_unknown():
    with pytest.raises(ValueError):
        species_gen(1026)


def test_design_gen_forms():
    assert design_gen(26, "", is_base_form=True) == 1
    assert design_gen(386, "ノーマルフォルム", is_base_form=True) == 3
    assert design_gen(26, "アローラのすがた", is_base_form=False) == 7
    assert design_gen(6, "メガリザードンX", is_base_form=False) is None


def test_parse_detail():
    html = (FIXTURES / "detail_0026-1.html").read_text()
    entry, edges, next_id = parse_detail("0026-1", html)
    assert (entry.dex_no, entry.form_index, entry.subname) == (26, 1, "アローラのすがた")
    assert entry.family_id == 25  # Pichu is 172; min over {172, 25, 26}
    assert entry.stage == 3
    assert (entry.species_gen, entry.design_gen) == (1, 7)
    assert entry.image_path == "images/0026-1.png"
    assert next_id == "0026-2"
    assert {(e.from_page_id, e.to_page_id) for e in edges} == {
        ("0172", "0025"),
        ("0025", "0026"),
        ("0025", "0026-1"),
    }
    assert not any(e.ambiguous for e in edges)


def test_tree_edges_branching():
    # Wurmple: 1-2-2 pairs by position
    wurmple = [["0265"], ["0266", "0268"], ["0267", "0269"]]
    assert [(e.from_page_id, e.to_page_id, e.ambiguous) for e in tree_edges(wurmple)] == [
        ("0265", "0266", False),
        ("0265", "0268", False),
        ("0266", "0267", False),
        ("0268", "0269", False),
    ]
    # Unequal multi-member stages cannot be resolved from the markup alone
    odd = [["a"], ["b", "c"], ["d", "e", "f"]]
    assert all(e.ambiguous for e in tree_edges(odd)[2:])


def test_build_tables_prefers_unambiguous_observation():
    manifest = pd.DataFrame({"page_id": ["0001", "0002", "0003"], "species_gen": [1, 1, 1]})
    edges = pd.DataFrame(
        {
            "from_page_id": ["0001", "0001", "0002"],
            "to_page_id": ["0002", "0002", "0003"],
            "ambiguous": [True, False, False],
        }
    )
    dataset, dedup = build_tables(manifest, edges)
    assert len(dedup) == 2 and not dedup["ambiguous"].any()
    assert dataset.set_index("page_id").loc["0002", "pre_evolution"] == "0001"
    assert dataset.set_index("page_id").loc["0002", "evolves_to"] == "0003"


def _toy_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for fam in range(60):
        gen = fam % 9 + 1
        for _ in range(rng.integers(1, 4)):
            rows.append({"family_id": fam, "species_gen": gen})
    return pd.DataFrame(rows)


def test_family_kfold_never_splits_a_family():
    df = _toy_df()
    for tr, te in family_kfold(df, "species_gen"):
        assert not set(df.loc[tr, "family_id"]) & set(df.loc[te, "family_id"])


def test_temporal_split_excludes_straddling_families():
    df = pd.DataFrame({"family_id": [1, 1, 2, 3], "species_gen": [1, 2, 1, 2]})
    tr, te = temporal_split(df, "species_gen", train_until=1)
    assert list(tr) == [2]
    assert list(te) == [1, 3]


def test_corn_roundtrip():
    y = torch.tensor([0, 3, 8])
    logits = torch.full((3, 8), -10.0)
    for i, rank in enumerate(y):
        logits[i, :rank] = 10.0
    assert torch.equal(corn_predict(logits), y)
    assert corn_loss(logits, y).item() < 1e-3


def _edges(*pairs, ambiguous=False):
    return pd.DataFrame(
        [
            {"from_page_id": a, "to_page_id": b, "ambiguous": ambiguous, "source": "zukan"}
            for a, b in pairs
        ]
    )


def test_overrides_add_remove_confirm():
    edges = pd.concat(
        [_edges(("0122", "0866"), ("0122-1", "0866"), ambiguous=True), _edges(("0439", "0122"))]
    )
    overrides = pd.DataFrame(
        {
            "action": ["remove", "confirm", "add"],
            "from_page_id": ["0122", "0122-1", "0665"],
            "to_page_id": ["0866", "0866", "0666"],
        }
    )
    out = apply_overrides(edges, overrides)
    got = {(r.from_page_id, r.to_page_id, r.ambiguous) for r in out.itertuples()}
    assert got == {("0122-1", "0866", False), ("0439", "0122", False), ("0665", "0666", False)}


def test_stale_override_fails_loudly():
    overrides = pd.DataFrame({"action": ["remove"], "from_page_id": ["x"], "to_page_id": ["y"]})
    with pytest.raises(ValueError):
        apply_overrides(_edges(("a", "b")), overrides)


def test_evo_status_and_stage():
    manifest = pd.DataFrame(
        {
            "page_id": ["0172", "0025", "0026", "0025-1", "0128"],
            "form_index": [0, 0, 0, 1, 0],
            "species_gen": [2, 1, 1, 1, 1],
        }
    )
    dataset, _ = build_tables(
        manifest, _edges(("0172", "0025"), ("0025", "0026")).drop(columns="source")
    )
    d = dataset.set_index("page_id")
    assert list(d["evo_status"]) == ["line", "line", "line", "form_only", "single"]
    assert d.loc["0026", "stage"] == 3 and d.loc["0128", "stage"] == 1
    assert pd.isna(d.loc["0025-1", "stage"])


def test_family_ids_cover_forms_outside_the_tree():
    from pokegen.evolution import family_ids

    pages = pd.Series(["0216", "0217", "0901", "0901-1", "0128"])
    fam = family_ids(pages, _edges(("0216", "0217"), ("0217", "0901")))
    assert fam == {"0216": 216, "0217": 216, "0901": 216, "0901-1": 216, "0128": 128}
