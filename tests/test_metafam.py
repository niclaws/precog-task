"""Unit tests on small hand-built family trees (run: .venv/Scripts/python -m pytest -q)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metafam.data import KG, relation_gender, relation_generation_offset  # noqa: E402
from metafam.graph import assign_generations, parent_dag  # noqa: E402
from metafam.linkpred import _ranks  # noqa: E402
from metafam.relatedness import Relatedness  # noqa: E402
from metafam.rules import RuleMiner  # noqa: E402
from metafam.synthetic import derive_triples  # noqa: E402

# Three generations:  gma+gpa -> mom, aunt ; mom+dad -> kid1, kid2 ; aunt+uncle_in_law -> cousin
PEOPLE = {
    "gma": "F",
    "gpa": "M",
    "mom": "F",
    "aunt": "F",
    "dad": "M",
    "inlaw": "M",
    "kid1": "F",
    "kid2": "M",
    "cousin": "F",
}
PARENTS = {
    "mom": ("gma", "gpa"),
    "aunt": ("gma", "gpa"),
    "kid1": ("mom", "dad"),
    "kid2": ("mom", "dad"),
    "cousin": ("aunt", "inlaw"),
}


@pytest.fixture(scope="module")
def kg():
    return KG(
        pd.DataFrame(
            derive_triples(PEOPLE, PARENTS), columns=["head", "relation", "tail"]
        )
    )


@pytest.mark.parametrize(
    "rel,g",
    [
        ("sisterOf", "F"),
        ("brotherOf", "M"),
        ("grandsonOf", "M"),
        ("granddaughterOf", "F"),
        ("girlCousinOf", "F"),
        ("boySecondCousinOf", "M"),
        ("greatGrandmotherOf", "F"),
        ("secondUncleOf", "M"),
        ("cousinOf", None),
    ],
)
def test_relation_gender(rel, g):
    assert relation_gender(rel) == g


@pytest.mark.parametrize(
    "rel,off",
    [
        ("motherOf", 1),
        ("sonOf", -1),
        ("grandmotherOf", 2),
        ("greatGrandsonOf", -3),
        ("auntOf", 1),
        ("nieceOf", -1),
        ("greatAuntOf", 2),
        ("secondAuntOf", 1),
        ("girlCousinOf", 0),
        ("sisterOf", 0),
        ("weirdOf", None),
    ],
)
def test_generation_offset(rel, off):
    assert relation_generation_offset(rel) == off


def test_derived_triples(kg):
    t = set(kg.as_tuples())
    assert ("gma", "grandmotherOf", "kid1") in t
    assert ("aunt", "auntOf", "kid2") in t
    assert ("kid1", "girlCousinOf", "cousin") in t
    assert ("kid2", "brotherOf", "kid1") in t
    assert ("kid1", "daughterOf", "dad") in t


def test_generations_place_married_in_people(kg):
    gen, violations = assign_generations(kg)
    assert violations == 0
    assert gen["gma"] == 0 and gen["mom"] == 1 and gen["kid1"] == 2
    assert gen["dad"] == 1 and gen["inlaw"] == 1  # married-in, no parents in the data


def test_relatedness_orders_relatives(kg):
    rel = Relatedness(parent_dag(kg))
    assert rel.coefficient("kid1", "mom") == pytest.approx(0.5)
    assert rel.coefficient("kid1", "kid2") == pytest.approx(0.5)
    assert rel.coefficient("kid1", "gma") == pytest.approx(0.25)
    assert rel.coefficient("kid1", "aunt") == pytest.approx(0.25)
    assert rel.coefficient("kid1", "cousin") == pytest.approx(0.125)
    assert rel.coefficient("kid1", "inlaw") == 0
    assert (
        rel.score("mom", "dad")["kcr"] > rel.score("kid1", "cousin")["kcr"]
    )  # spouses are close kin
    assert rel.score("kid1", "inlaw")["kcr"] > 0  # uncle by marriage is still related


def test_rule_metrics(kg):
    miner = RuleMiner(kg)
    r = miner.evaluate(("sisterOf", "motherOf"), "auntOf")
    # aunt is the only sister-of-a-mother: aunt->kid1, aunt->kid2 (mom->cousin too)
    assert r.body_size == 3 and r.support == 3 and r.confidence == 1.0
    inv = miner.evaluate(("daughterOf^-1",), "motherOf", "F")
    assert inv.confidence == 1.0
    assert miner.ground_examples(r, 1)


def test_filtered_tie_aware_rank():
    scores = torch.tensor([[0.9, 0.5, 0.5, 0.1]])
    # target 1 ties with 2; entity 0 is another true answer and gets filtered
    ranks = _ranks(scores, torch.tensor([1]), [{0, 1}])
    assert ranks.item() == pytest.approx(1.5)
