"""Graph views of the KG and genealogical structure (generations, families)."""

from __future__ import annotations

from collections import defaultdict, deque

import networkx as nx

from .data import KG, relation_generation_offset


def multidigraph(kg: KG) -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()
    G.add_nodes_from(kg.entities)
    for h, r, t in kg.as_tuples():
        G.add_edge(h, t, key=r, relation=r)
    return G


def undirected_graph(kg: KG, relations: set[str] | None = None) -> nx.Graph:
    """Simple undirected graph; edge weight = number of triples between the pair.

    Each edge also carries the set of relation names linking the two people.
    """
    G = nx.Graph()
    G.add_nodes_from(kg.entities)
    for h, r, t in kg.as_tuples():
        if relations is not None and r not in relations:
            continue
        if G.has_edge(h, t):
            G[h][t]["weight"] += 1
            G[h][t]["relations"].add(r)
        else:
            G.add_edge(h, t, weight=1, relations={r})
    return G


def parent_dag(kg: KG) -> nx.DiGraph:
    """parent -> child DiGraph over all people (isolated people included)."""
    D = nx.DiGraph()
    D.add_nodes_from(kg.entities)
    D.add_edges_from(kg.parent_edges())
    return D


def spouse_pairs(dag: nx.DiGraph) -> set[frozenset]:
    """Co-parents of a common child are treated as a couple."""
    pairs = set()
    for child in dag.nodes:
        ps = list(dag.predecessors(child))
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                pairs.add(frozenset((ps[i], ps[j])))
    return pairs


def nuclear_families(dag: nx.DiGraph) -> list[dict]:
    """Group children by their parent set: each group = parents + children."""
    groups: dict[frozenset, list[str]] = defaultdict(list)
    for child in dag.nodes:
        ps = frozenset(dag.predecessors(child))
        if ps:
            groups[ps].append(child)
    return [{"parents": sorted(p), "children": sorted(c)} for p, c in groups.items()]


def assign_generations(kg: KG) -> tuple[dict[str, int], int]:
    """Assign an integer generation per person (0 = oldest in their family).

    Every triple whose relation implies a generation offset (parent +1,
    grandparent +2, sibling/cousin 0, ...) is a constraint
    gen(tail) - gen(head) = offset. Constraints are propagated with BFS over each
    connected component, then each component is shifted so its minimum is 0.
    Married-in spouses (no parents in the data) get placed correctly through the
    sibling-in-law / co-parent constraints instead of all landing at level 0.

    Returns (generation, number_of_violated_constraints).
    """
    adj: dict[str, list[tuple[str, int]]] = defaultdict(list)
    constraints = []
    for h, r, t in kg.as_tuples():
        off = relation_generation_offset(r)
        if off is None or h == t:
            continue
        adj[h].append((t, off))
        adj[t].append((h, -off))
        constraints.append((h, t, off))

    gen: dict[str, int] = {}
    for start in kg.entities:
        if start in gen:
            continue
        gen[start] = 0
        comp = [start]
        q = deque([start])
        while q:
            u = q.popleft()
            for v, off in adj[u]:
                if v not in gen:
                    gen[v] = gen[u] + off
                    comp.append(v)
                    q.append(v)
        lo = min(gen[c] for c in comp)
        for c in comp:
            gen[c] -= lo
    violations = sum(1 for h, t, off in constraints if gen[t] - gen[h] != off)
    return gen, violations


def families(G: nx.Graph) -> list[set[str]]:
    """Connected components, largest first (in MetaFam each is one family)."""
    return sorted(nx.connected_components(G), key=len, reverse=True)
