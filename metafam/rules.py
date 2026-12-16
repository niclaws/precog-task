"""AMIE-style closed path rule mining for the family KG.

A rule is a *path* body from X to Z plus a head atom::

    r1(X, Y1) ∧ r2(Y1, Y2) ∧ ... ∧ rk(Y_{k-1}, Z)  ⇒  r(X, Z)      [optionally ∧ gender(X)=g]

Body atoms may be traversed backwards (written ``r^-1``), so inverse rules
``motherOf(X,Y) ⇒ sonOf(Y,X)`` are paths of length 1 with an inverted atom.

Metrics (Galárraga et al., AMIE 2013), counted on distinct (X, Z) pairs:
* support          #(X,Z) where body and head both hold
* body_size        #(X,Z) where the body holds
* confidence       support / body_size  (closed-world)
* pca_confidence   support / #(X,Z) in body with X having *some* head-relation fact
                   (partial-completeness assumption: missing facts are unknown, not false)
* head_coverage    support / #facts of the head relation
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import product

from .data import KG

INV = "^-1"


def _base(rel: str) -> tuple[str, bool]:
    return (rel[: -len(INV)], True) if rel.endswith(INV) else (rel, False)


def _inverse(rel: str) -> str:
    name, inv = _base(rel)
    return name if inv else name + INV


@dataclass
class Rule:
    body: tuple[str, ...]  # path of (possibly inverted) relations from X to Z
    head: str
    gender: str | None = None  # optional unary constraint on X
    support: int = 0
    body_size: int = 0
    pca_body_size: int = 0
    head_size: int = 0
    examples: list = field(default_factory=list)

    @property
    def confidence(self) -> float:
        return self.support / self.body_size if self.body_size else 0.0

    @property
    def pca_confidence(self) -> float:
        return self.support / self.pca_body_size if self.pca_body_size else 0.0

    @property
    def head_coverage(self) -> float:
        return self.support / self.head_size if self.head_size else 0.0

    @property
    def uses_head_relation(self) -> bool:
        """True for 'recursive' rules like sisterOf ∧ girlCousinOf ⇒ girlCousinOf."""
        return any(_base(r)[0] == self.head for r in self.body)

    @property
    def kind(self) -> str:
        if len(self.body) == 1:
            return "inverse" if _base(self.body[0])[1] else "implication"
        return f"horn (len {len(self.body)})"

    def variables(self) -> list[str]:
        if len(self.body) == 1:
            return ["X", "Z"]
        if len(self.body) == 2:
            return ["X", "Y", "Z"]
        return ["X"] + [f"Y{i}" for i in range(1, len(self.body))] + ["Z"]

    def __str__(self) -> str:
        vs = self.variables()
        atoms = []
        for i, r in enumerate(self.body):
            name, inv = _base(r)
            a, b = (vs[i + 1], vs[i]) if inv else (vs[i], vs[i + 1])
            atoms.append(f"{name}({a},{b})")
        if self.gender:
            atoms.append(f"{'female' if self.gender == 'F' else 'male'}(X)")
        return " ∧ ".join(atoms) + f"  ⇒  {self.head}(X,Z)"

    def as_row(self) -> dict:
        return {
            "rule": str(self),
            "kind": self.kind,
            "length": len(self.body),
            "head": self.head,
            "support": self.support,
            "body_size": self.body_size,
            "confidence": round(self.confidence, 4),
            "pca_confidence": round(self.pca_confidence, 4),
            "head_coverage": round(self.head_coverage, 4),
            "gendered": bool(self.gender),
            "uses_head_relation": self.uses_head_relation,
        }


class RuleMiner:
    def __init__(self, kg: KG):
        self.kg = kg
        self.facts = kg.as_tuples()
        self.gender, _ = kg.infer_gender()
        self.adj: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        self.pair_rels: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.heads_of: dict[str, set[str]] = defaultdict(set)
        self.rel_size: Counter = Counter()
        for h, r, t in self.facts:
            self.adj[r][h].add(t)
            self.adj[r + INV][t].add(h)
            self.pair_rels[(h, t)].add(r)
            self.heads_of[r].add(h)
        for rs in self.pair_rels.values():
            for r in rs:
                self.rel_size[r] += 1
        self.relations = sorted({r for _, r, _ in self.facts})
        self.ext_relations = self.relations + [r + INV for r in self.relations]

    # ------------------------------------------------------------------ grounding
    def body_pairs(
        self, body: tuple[str, ...], gender: str | None = None
    ) -> set[tuple[str, str]]:
        """All (X, Z) pairs (X != Z) connected by the body path."""
        if len(body) >= 3:
            return self._body_pairs_simple_paths(body, gender)
        pairs = set()
        for x, mids in self.adj[body[0]].items():
            if gender and self.gender.get(x) != gender:
                continue
            frontier = set(mids)
            for r in body[1:]:
                nxt = set()
                step = self.adj[r]
                for y in frontier:
                    nxt |= step.get(y, set())
                frontier = nxt
                if not frontier:
                    break
            pairs.update((x, z) for z in frontier if z != x)
        return pairs

    def _body_pairs_simple_paths(self, body, gender=None) -> set[tuple[str, str]]:
        """Like body_pairs but only over paths that never revisit a person.

        Without this, length-3 bodies such as daughterOf(X,Y1) ∧ motherOf(Y1,X) ∧ r(X,Z)
        walk back to X and trivially "entail" r(X,Z).
        """
        pairs = set()
        for x in self.adj[body[0]]:
            if gender and self.gender.get(x) != gender:
                continue
            paths = [(x,)]
            for r in body:
                step = self.adj[r]
                paths = [
                    p + (y,) for p in paths for y in step.get(p[-1], ()) if y not in p
                ]
                if not paths:
                    break
            pairs.update((x, p[-1]) for p in paths)
        return pairs

    def ground_examples(self, rule: Rule, k: int = 3) -> list[str]:
        """Concrete instantiations (with intermediate people) where body and head hold."""
        out = []
        for x in sorted(self.adj[rule.body[0]]):
            if rule.gender and self.gender.get(x) != rule.gender:
                continue
            paths = [[x]]
            for r in rule.body:
                paths = [
                    p + [y]
                    for p in paths
                    for y in sorted(self.adj[r].get(p[-1], ()))
                    if y not in p
                ]
            for p in paths:
                if rule.head in self.pair_rels.get((x, p[-1]), ()):
                    atoms = []
                    for i, r in enumerate(rule.body):
                        name, inv = _base(r)
                        a, b = (p[i + 1], p[i]) if inv else (p[i], p[i + 1])
                        atoms.append(f"({a}, {name}, {b})")
                    g = (
                        f" ∧ {x} is {'female' if rule.gender == 'F' else 'male'}"
                        if rule.gender
                        else ""
                    )
                    out.append(
                        " ∧ ".join(atoms) + g + f" ⇒ ({x}, {rule.head}, {p[-1]})"
                    )
                    break
            if len(out) >= k:
                break
        return out

    def counterexamples(self, rule: Rule, k: int = 2) -> list[str]:
        bad = [
            (x, z)
            for x, z in sorted(self.body_pairs(rule.body, rule.gender))
            if rule.head not in self.pair_rels.get((x, z), ())
        ]
        return [
            f"({x}, {rule.head}, {z}) missing; known: {sorted(self.pair_rels.get((x, z), [])) or '-'}"
            for x, z in bad[:k]
        ]

    # ------------------------------------------------------------------ scoring / mining
    def _score_body(self, body, gender=None, pairs=None) -> list[Rule]:
        if pairs is None:
            pairs = self.body_pairs(body, gender)
        if not pairs:
            return []
        support: Counter = Counter()
        for p in pairs:
            for r in self.pair_rels.get(p, ()):
                support[r] += 1
        if len(body) == 1:  # don't report the trivial rule r(X,Z) => r(X,Z)
            support.pop(body[0], None)
        x_count = Counter(x for x, _ in pairs)
        rules = []
        for head, s in support.items():
            pca = sum(c for x, c in x_count.items() if x in self.heads_of[head])
            rules.append(
                Rule(
                    body=tuple(body),
                    head=head,
                    gender=gender,
                    support=s,
                    body_size=len(pairs),
                    pca_body_size=pca,
                    head_size=self.rel_size[head],
                )
            )
        return rules

    def evaluate(
        self, body: tuple[str, ...], head: str, gender: str | None = None
    ) -> Rule:
        """Score one hypothesised rule (zero support if it never fires)."""
        body = tuple(body)
        for rule in self._score_body(body, gender):
            if rule.head == head:
                return rule
        return Rule(
            body=body,
            head=head,
            gender=gender,
            body_size=len(self.body_pairs(body, gender)),
            head_size=self.rel_size[head],
        )

    def mine(
        self,
        max_len: int = 2,
        len3_relations: list[str] | None = None,
        min_support: int = 5,
        min_conf: float = 0.1,
        gendered: bool = True,
    ) -> list[Rule]:
        rules: list[Rule] = []
        bodies = [(r,) for r in self.ext_relations]
        if max_len >= 2:
            bodies += [
                b
                for b in product(self.ext_relations, repeat=2)
                if b[1] != _inverse(b[0])
            ]
        if max_len >= 3:
            rels3 = len3_relations or self.relations
            ext3 = rels3 + [r + INV for r in rels3]
            bodies += [
                b
                for b in product(ext3, repeat=3)
                if b[1] != _inverse(b[0]) and b[2] != _inverse(b[1])
            ]
        for body in bodies:
            pairs = self.body_pairs(body)
            if not pairs:
                continue
            plain_conf = {}
            for rule in self._score_body(body, pairs=pairs):
                plain_conf[rule.head] = rule.confidence
                if rule.support >= min_support and rule.confidence >= min_conf:
                    rules.append(rule)
            if gendered:
                for g in ("F", "M"):
                    g_pairs = {(x, z) for x, z in pairs if self.gender.get(x) == g}
                    for rule in self._score_body(body, g, pairs=g_pairs):
                        # keep gendered rules only when the gender constraint matters
                        if rule.support >= min_support and rule.confidence >= max(
                            min_conf, plain_conf.get(rule.head, 0.0) + 0.1
                        ):
                            rules.append(rule)
        rules.sort(key=lambda r: (-r.confidence, -r.support))
        return rules
