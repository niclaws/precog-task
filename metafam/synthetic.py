"""Synthetic MetaFam-like data, used for tests and smoke runs before the real data is present.

Families are grown from a founder couple; children marry in-laws whose own
parents are not in the data (exactly what makes "married-in" people interesting
in the real graph). All kinship relations are then derived from the pedigree
via lowest-common-ancestor distances, mirroring the MetaFam vocabulary.
"""

from __future__ import annotations

import random
from pathlib import Path

FEMALE_NAMES = [
    "olivia",
    "katharina",
    "emma",
    "paula",
    "selina",
    "isabella",
    "lena",
    "johanna",
    "mia",
    "lara",
]
MALE_NAMES = [
    "dominik",
    "oskar",
    "adam",
    "fabian",
    "leon",
    "jonas",
    "nico",
    "felix",
    "paul",
    "lukas",
]

# (generations a->LCA, generations b->LCA) -> (female relation, male relation) for "a REL b"
LCA_RELATIONS = {
    (0, 1): ("motherOf", "fatherOf"),
    (0, 2): ("grandmotherOf", "grandfatherOf"),
    (0, 3): ("greatGrandmotherOf", "greatGrandfatherOf"),
    (1, 0): ("daughterOf", "sonOf"),
    (2, 0): ("granddaughterOf", "grandsonOf"),
    (3, 0): ("greatGranddaughterOf", "greatGrandsonOf"),
    (1, 1): ("sisterOf", "brotherOf"),
    (1, 2): ("auntOf", "uncleOf"),
    (2, 1): ("nieceOf", "nephewOf"),
    (1, 3): ("greatAuntOf", "greatUncleOf"),
    (3, 1): ("greatNieceOf", "greatNephewOf"),
    (2, 2): ("girlCousinOf", "boyCousinOf"),
    (2, 3): ("secondAuntOf", "secondUncleOf"),
    (3, 2): ("girlFirstCousinOnceRemovedOf", "boyFirstCousinOnceRemovedOf"),
    (3, 3): ("girlSecondCousinOf", "boySecondCousinOf"),
}


def generate_families(n_families: int = 6, n_generations: int = 4, seed: int = 0):
    """Return (people: dict name->gender, parents: dict child->(mother, father))."""
    rng = random.Random(seed)
    counter = 0
    people: dict[str, str] = {}
    parents: dict[str, tuple[str, str]] = {}

    def new_person(gender: str) -> str:
        nonlocal counter
        name = rng.choice(FEMALE_NAMES if gender == "F" else MALE_NAMES) + str(counter)
        counter += 1
        people[name] = gender
        return name

    for _ in range(n_families):
        couples = [(new_person("F"), new_person("M"))]
        for gen in range(1, n_generations):
            next_couples = []
            for mother, father in couples:
                for _ in range(rng.randint(1, 3)):
                    child = new_person(rng.choice("FM"))
                    parents[child] = (mother, father)
                    if gen < n_generations - 1 and rng.random() < 0.8:
                        spouse = new_person(
                            "M" if people[child] == "F" else "F"
                        )  # married in
                        couple = (
                            (child, spouse) if people[child] == "F" else (spouse, child)
                        )
                        next_couples.append(couple)
            couples = next_couples
    return people, parents


def _ancestor_depths(
    person: str, parents: dict[str, tuple[str, str]]
) -> dict[str, int]:
    depths = {person: 0}
    frontier = [person]
    while frontier:
        nxt = []
        for p in frontier:
            for par in parents.get(p, ()):
                if par not in depths:
                    depths[par] = depths[p] + 1
                    nxt.append(par)
        frontier = nxt
    return depths


def derive_triples(
    people: dict[str, str], parents: dict[str, tuple[str, str]]
) -> list[tuple[str, str, str]]:
    anc = {p: _ancestor_depths(p, parents) for p in people}
    triples = []
    names = list(people)
    for a in names:
        for b in names:
            if a == b:
                continue
            common = set(anc[a]) & set(anc[b])
            if not common:
                continue
            # lowest common ancestor = minimal total distance
            lca = min(common, key=lambda c: (anc[a][c] + anc[b][c], c))
            key = (anc[a][lca], anc[b][lca])
            if key == (1, 1) and set(parents.get(a, ())) != set(parents.get(b, ())):
                continue  # half-siblings are not modelled
            rel = LCA_RELATIONS.get(key)
            if rel:
                triples.append((a, rel[0] if people[a] == "F" else rel[1], b))
    return triples


def write_synthetic_dataset(
    out_dir: str | Path, n_families: int = 6, seed: int = 0, test_frac: float = 0.3
) -> None:
    """Write train.txt / test.txt; test holds a fraction of motherOf/fatherOf triples."""
    rng = random.Random(seed)
    people, parents = generate_families(n_families=n_families, seed=seed)
    triples = derive_triples(people, parents)
    rng.shuffle(triples)
    test, train = [], []
    for t in triples:
        if t[1] in ("motherOf", "fatherOf") and rng.random() < test_frac:
            test.append(t)
        else:
            train.append(t)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.txt", train), ("test.txt", test)):
        (out / name).write_text(
            "\n".join(" ".join(r) for r in rows) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Write a synthetic MetaFam-like dataset")
    ap.add_argument("--out", default="data_synthetic")
    ap.add_argument("--families", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    write_synthetic_dataset(args.out, n_families=args.families, seed=args.seed)
    print(f"wrote {args.out}/train.txt and test.txt")
