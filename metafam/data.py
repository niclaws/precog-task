"""Loading MetaFam triples and deriving simple per-person attributes.

A triple ``(h, r, t)`` such as ``olivia0 daughterOf katharina1`` reads as
"h is the r of t". Relation names are gendered with respect to the *head*
(``sisterOf`` -> head is female), which lets us infer everyone's gender.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DATASET_URL = (
    "https://iiithydresearch-my.sharepoint.com/:f:/g/personal/sumit_k_research_iiit_ac_in/"
    "IgAuiwJAAkNxS7ZKZJN5UQRUAQyEpKvPD-WrcESqRgX1IXg?e=h6LSZO"
)

# Relations where the head is the parent / the child of the tail.
PARENT_RELATIONS = {"motherOf", "fatherOf"}
CHILD_RELATIONS = {"sonOf", "daughterOf"}

_FEMALE_WORDS = (
    "mother",
    "daughter",
    "sister",
    "aunt",
    "niece",
    "girl",
    "wife",
    "woman",
)
_MALE_WORDS = ("father", "son", "brother", "uncle", "nephew", "boy", "husband", "man")


def relation_gender(relation: str) -> str | None:
    """Gender of the *head* implied by a relation name ('F', 'M' or None)."""
    name = relation.lower()
    # Female words are checked first: "woman" contains "man", but no male
    # relation name contains a female word ("brother" holds "other", not "mother").
    if any(w in name for w in _FEMALE_WORDS):
        return "F"
    if any(w in name for w in _MALE_WORDS):
        return "M"
    return None


def relation_generation_offset(relation: str) -> int | None:
    """generation(tail) - generation(head) implied by a relation, if known.

    motherOf -> +1 (tail is one generation below), sonOf -> -1,
    grandmotherOf -> +2, greatGrandsonOf -> -3, auntOf -> +1, nieceOf -> -1,
    greatAuntOf -> +2, secondAuntOf -> +1 (parent's cousin), cousins/siblings -> 0.
    """
    words = [w.lower() for w in re.findall(r"[A-Z]?[a-z]+", relation)]
    words = [w for w in words if w != "of"]
    joined = "".join(words)
    n_great = joined.count("great")
    has_grand = "grand" in joined
    core = (
        joined.replace("great", "")
        .replace("grand", "")
        .replace("second", "")
        .replace("third", "")
    )
    for prefix in ("girl", "boy"):
        if core.startswith(prefix):
            core = core[len(prefix) :]
    up = {"mother": 1, "father": 1, "parent": 1, "aunt": 1, "uncle": 1}
    down = {"son": -1, "daughter": -1, "child": -1, "niece": -1, "nephew": -1}
    same = {"sister", "brother", "sibling", "cousin", "wife", "husband", "spouse"}
    if core in same:
        return 0
    if core in up:
        base, sign = up[core], 1
    elif core in down:
        base, sign = down[core], -1
    else:
        return None
    return base + sign * (n_great + int(has_grand))


def load_triples(path: str | Path) -> pd.DataFrame:
    """Read a whitespace separated ``head relation tail`` file into a DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download train.txt / test.txt from\n  {DATASET_URL}\n"
            f"and place them in {path.parent}."
        )
    rows = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 3:
                raise ValueError(
                    f"{path}:{lineno}: expected 3 fields, got {len(parts)}: {line!r}"
                )
            rows.append(parts)
    return pd.DataFrame(rows, columns=["head", "relation", "tail"])


@dataclass
class KG:
    """A thin, convenient wrapper around a triple table."""

    triples: pd.DataFrame

    @property
    def entities(self) -> list[str]:
        return sorted(set(self.triples["head"]) | set(self.triples["tail"]))

    @property
    def relations(self) -> list[str]:
        return sorted(self.triples["relation"].unique())

    def as_tuples(self) -> list[tuple[str, str, str]]:
        return list(self.triples.itertuples(index=False, name=None))

    def infer_gender(self) -> tuple[dict[str, str], dict[str, Counter]]:
        """Majority vote over gendered relations where the person is the head.

        Returns (gender, votes) so conflicts can be inspected.
        """
        votes: dict[str, Counter] = defaultdict(Counter)
        for h, r, _ in self.as_tuples():
            g = relation_gender(r)
            if g:
                votes[h][g] += 1
        gender = {p: c.most_common(1)[0][0] for p, c in votes.items()}
        for p in self.entities:
            gender.setdefault(p, "U")
        return gender, votes

    def parent_edges(self) -> set[tuple[str, str]]:
        """Set of (parent, child) pairs from mother/father/son/daughter triples."""
        edges = set()
        for h, r, t in self.as_tuples():
            if r in PARENT_RELATIONS:
                edges.add((h, t))
            elif r in CHILD_RELATIONS:
                edges.add((t, h))
        return edges


def load_kg(data_dir: str | Path, split: str = "train") -> KG:
    return KG(load_triples(Path(data_dir) / f"{split}.txt"))
