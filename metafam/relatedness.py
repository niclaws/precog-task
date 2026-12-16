"""A genealogical relatedness score that goes beyond hop counts.

Why not hops: in MetaFam nearly every pair of relatives is linked by a *direct*
triple (grandmotherOf, secondAuntOf, girlCousinOf, ...), so the hop distance
between a sibling and a second cousin is 1 in both cases.

Kinship-Community Relatedness (KCR) combines three signals:

1. **Coefficient of relationship** r(a, b) (Wright, 1922) on the parent DAG:
       r(a, b) = sum over lowest common ancestors A of (1/2)^(d(a,A) + d(b,A))
   (a person counts as their own ancestor at distance 0, so parent/child = 0.5,
   full siblings = 0.5, grandparent = 0.25, first cousins = 0.125, ...).
2. **Affinal (in-law) kinship**: spouses share no blood but are close family;
   r_aff(a, b) = 1/2 * max(r(a, s) for s in spouses(b), r(s, b) for s in spouses(a)),
   and spouses themselves get 1 (so lambda * 1 = 0.5 with the default lambda).
   It is only used for people with no blood link (r = 0), so blood relatives
   are not double counted through their parents' marriages.
3. **Community context**: a small bonus gamma when a and b fall in the same
   detected community (same household / branch), which breaks ties between
   equally related people who actually live in the same branch.

    KCR(a, b) = r(a, b) + lambda * r_aff(a, b) + gamma * [community(a) == community(b)]
"""

from __future__ import annotations

from functools import lru_cache

import networkx as nx


class Relatedness:
    def __init__(
        self,
        dag: nx.DiGraph,
        community: dict[str, int] | None = None,
        lam: float = 0.5,
        gamma: float = 0.05,
    ):
        self.dag = dag
        self.community = community or {}
        self.lam, self.gamma = lam, gamma
        self.spouses: dict[str, set[str]] = {n: set() for n in dag.nodes}
        for child in dag.nodes:
            ps = list(dag.predecessors(child))
            for p in ps:
                self.spouses[p].update(q for q in ps if q != p)
        self._anc = lru_cache(maxsize=None)(self._ancestor_depths)

    def _ancestor_depths(self, person: str) -> dict[str, int]:
        depths = {person: 0}
        frontier = [person]
        while frontier:
            nxt = []
            for p in frontier:
                for par in self.dag.predecessors(p):
                    if par not in depths:
                        depths[par] = depths[p] + 1
                        nxt.append(par)
            frontier = nxt
        return depths

    def coefficient(self, a: str, b: str) -> float:
        if a == b:
            return 1.0
        da, db = self._anc(a), self._anc(b)
        common = set(da) & set(db)
        if not common:
            return 0.0
        # lowest common ancestors: no descendant of theirs is also a common ancestor
        lowest = [
            c
            for c in common
            if not any(child in common for child in self.dag.successors(c))
        ]
        return sum(0.5 ** (da[c] + db[c]) for c in lowest)

    def affinal(self, a: str, b: str) -> float:
        if b in self.spouses.get(a, ()):
            return 1.0
        via = [self.coefficient(a, s) for s in self.spouses.get(b, ())]
        via += [self.coefficient(s, b) for s in self.spouses.get(a, ())]
        return 0.5 * max(via, default=0.0)

    def score(self, a: str, b: str) -> dict[str, float]:
        r = self.coefficient(a, b)
        aff = (
            self.affinal(a, b) if r == 0 else 0.0
        )  # in-law term only for non-blood relatives
        same = float(
            a in self.community and self.community.get(a) == self.community.get(b)
        )
        return {
            "consanguinity": r,
            "affinal": aff,
            "same_community": same,
            "kcr": r + self.lam * aff + self.gamma * same,
        }

    def closest_relatives(
        self, person: str, candidates, k: int = 10
    ) -> list[tuple[str, float]]:
        scored = [(c, self.score(person, c)["kcr"]) for c in candidates if c != person]
        return sorted(scored, key=lambda x: -x[1])[:k]
