"""Generation labels.

Two label definitions are kept side by side because they disagree on alternate forms:

- species_gen: the generation in which the national dex number debuted.
- design_gen:  the generation in which *this particular design* debuted
               (e.g. Alolan Raichu is species_gen=1 but design_gen=7).

Only base forms are unambiguous. For alternate forms, design_gen is inferred from the
form's subname and returns None when the rule set cannot decide.
"""

from __future__ import annotations

# Last national dex number of each generation (inclusive).
GEN_LAST_DEX: dict[int, int] = {
    1: 151,
    2: 251,
    3: 386,
    4: 493,
    5: 649,
    6: 721,
    7: 809,  # includes Meltan / Melmetal (808, 809)
    8: 905,  # includes Legends: Arceus additions (899-905)
    9: 1025,
}
NUM_GENERATIONS = len(GEN_LAST_DEX)

# Substrings of the zukan subname that identify a form's debut generation.
# Order matters: the first match wins.
FORM_GEN_RULES: list[tuple[str, int]] = [
    ("アローラ", 7),
    ("ガラル", 8),
    ("ヒスイ", 8),
    ("キョダイマックス", 8),
    ("パルデア", 9),
    # Mega Evolutions span gen 6-7 (X/Y, ORAS) and gen 9 (Legends: Z-A); the name alone
    # does not tell them apart, so they are left undecided on purpose.
]


def species_gen(dex_no: int) -> int:
    if dex_no < 1:
        raise ValueError(f"invalid dex number: {dex_no}")
    for gen, last in GEN_LAST_DEX.items():
        if dex_no <= last:
            return gen
    raise ValueError(f"dex number {dex_no} is beyond the known generations; update GEN_LAST_DEX")


def design_gen(dex_no: int, subname: str, is_base_form: bool) -> int | None:
    """Debut generation of the design shown, or None if it cannot be decided.

    Base forms (zukan pages without a "-N" suffix) may still carry a subname such as
    "ノーマルフォルム"; they always debuted together with the species.
    """
    if is_base_form:
        return species_gen(dex_no)
    for keyword, gen in FORM_GEN_RULES:
        if keyword in subname:
            return gen
    return None
