"""Task 2: Family clusters - community detection, evaluation and a relatedness metric.

Methods: Louvain (modularity optimisation), Label Propagation and Greedy (CNM)
modularity, run on the full kinship graph; Louvain is also run on the
"genealogical backbone" (parent-child + spouse edges only).

Run:  python scripts/task2_communities.py --data-dir data
"""

from __future__ import annotations

from collections import Counter, defaultdict

import _common
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from metafam.data import load_kg
from metafam.graph import (
    assign_generations,
    families,
    nuclear_families,
    parent_dag,
    spouse_pairs,
    undirected_graph,
)
from metafam.plotting import draw_family, plt, save
from metafam.relatedness import Relatedness


def to_labels(communities) -> dict[str, int]:
    return {n: i for i, c in enumerate(communities) for n in c}


def household_labels(dag: nx.DiGraph, people) -> dict[str, int]:
    """Nuclear household: people with children -> their own couple; others -> their parents' couple."""
    key: dict[str, frozenset] = {}
    for p in people:
        kids = list(dag.successors(p))
        if kids:
            key[p] = frozenset(dag.predecessors(kids[0])) | {p}
        elif dag.in_degree(p):
            key[p] = frozenset(dag.predecessors(p))
        else:
            key[p] = frozenset({p})
    ids = {k: i for i, k in enumerate(sorted(set(key.values()), key=sorted))}
    return {p: ids[key[p]] for p in people}


def participation_coefficient(G: nx.Graph, labels: dict) -> dict[str, float]:
    pc = {}
    for n in G:
        k = G.degree(n)
        if k == 0:
            pc[n] = 0.0
            continue
        counts = Counter(labels[m] for m in G[n])
        pc[n] = 1 - sum((c / k) ** 2 for c in counts.values())
    return pc


def evaluate(G, comms, people, comp_lab, house_lab) -> dict:
    lab = to_labels(comms)
    cov, perf = nx.community.partition_quality(G, comms)
    y = [lab[p] for p in people]
    sizes = [len(c) for c in comms]
    conductances = [
        nx.conductance(G, c) for c in comms if 0 < len(c) < len(G) and G.degree(c)
    ]
    return {
        "communities": len(comms),
        "modularity": nx.community.modularity(G, comms, weight="weight"),
        "coverage": cov,
        "performance": perf,
        "mean_conductance": float(np.mean(conductances)) if conductances else 0.0,
        "size_mean": float(np.mean(sizes)),
        "size_max": max(sizes),
        "NMI_vs_families": normalized_mutual_info_score(
            [comp_lab[p] for p in people], y
        ),
        "ARI_vs_families": adjusted_rand_score([comp_lab[p] for p in people], y),
        "NMI_vs_households": normalized_mutual_info_score(
            [house_lab[p] for p in people], y
        ),
        "ARI_vs_households": adjusted_rand_score([house_lab[p] for p in people], y),
    }


def describe_communities(comms, comp_lab, gen, dag, nfs) -> pd.DataFrame:
    rows = []
    for i, c in enumerate(comms):
        c = set(c)
        fam_counts = Counter(comp_lab[p] for p in c)
        gens = [gen[p] for p in c]
        whole_nf = [f for f in nfs if set(f["parents"]) | set(f["children"]) <= c]
        touched_nf = [f for f in nfs if (set(f["parents"]) | set(f["children"])) & c]
        couples_split = sum(
            1
            for f in nfs
            if len(f["parents"]) == 2
            and (f["parents"][0] in c) != (f["parents"][1] in c)
        )
        if len(touched_nf) <= 1 or (
            len(whole_nf) == 1
            and len(c) <= len(whole_nf[0]["parents"]) + len(whole_nf[0]["children"])
        ):
            kind = "nuclear family"
        elif max(gens) - min(gens) + 1 >= 3:
            kind = "extended family (3+ gen branch)"
        else:
            kind = "extended family (same-gen kin group)"
        rows.append(
            {
                "community": i,
                "size": len(c),
                "family_purity": max(fam_counts.values()) / len(c),
                "generations_spanned": max(gens) - min(gens) + 1,
                "min_gen": min(gens),
                "max_gen": max(gens),
                "nuclear_families_fully_inside": len(whole_nf),
                "nuclear_families_touched": len(touched_nf),
                "couples_split_at_boundary": couples_split,
                "type": kind,
            }
        )
    return pd.DataFrame(rows)


def main():
    ap = _common.parser(__doc__)
    ap.add_argument("--resolution", type=float, default=1.0)
    args = ap.parse_args()
    out = _common.out_dir(args.out, "task2")
    kg = load_kg(args.data_dir, "train")
    people = kg.entities
    G = undirected_graph(kg)
    dag = parent_dag(kg)
    gen, _ = assign_generations(kg)
    gender, _ = kg.infer_gender()
    comps = families(G)
    comp_lab = to_labels(comps)
    house_lab = household_labels(dag, people)
    nfs = nuclear_families(dag)

    backbone = nx.Graph()
    backbone.add_nodes_from(people)
    backbone.add_edges_from(dag.to_undirected().edges, weight=1)
    backbone.add_edges_from((tuple(c) for c in spouse_pairs(dag)), weight=1)

    # ------------------------------------------------------------------ run methods
    _common.section("Community detection")
    runs = {
        "Louvain (full graph)": (
            G,
            nx.community.louvain_communities(
                G, weight="weight", resolution=args.resolution, seed=args.seed
            ),
        ),
        "Label propagation (full graph)": (
            G,
            list(nx.community.label_propagation_communities(G)),
        ),
        "Greedy modularity / CNM (full graph)": (
            G,
            nx.community.greedy_modularity_communities(G, weight="weight"),
        ),
        "Louvain (parent+spouse backbone)": (
            backbone,
            nx.community.louvain_communities(backbone, seed=args.seed),
        ),
    }
    results = {}
    for name, (graph, comms) in runs.items():
        comms = [set(c) for c in comms]
        runs[name] = (graph, comms)
        results[name] = evaluate(graph, comms, people, comp_lab, house_lab)
        # also score the backbone partition on the full graph for a fair comparison
        if graph is backbone:
            results[name]["modularity_on_full_graph"] = nx.community.modularity(
                G, comms, weight="weight"
            )
    # reference partitions
    results["Reference: connected components"] = evaluate(
        G, comps, people, comp_lab, house_lab
    )
    house_comms = defaultdict(set)
    for p, h in house_lab.items():
        house_comms[h].add(p)
    results["Reference: nuclear households"] = evaluate(
        G, list(house_comms.values()), people, comp_lab, house_lab
    )
    res = pd.DataFrame(results).T
    res.to_csv(out / "community_metrics.csv")
    print(res.round(4).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    res["modularity"].plot.barh(ax=axes[0], color="#4c72b0")
    axes[0].set(title="Modularity", xlabel="Q")
    res[["NMI_vs_families", "NMI_vs_households"]].plot.barh(ax=axes[1])
    axes[1].set(title="Agreement with family units (NMI)")
    axes[1].set_yticklabels([])
    save(fig, out / "community_quality.png")

    # Louvain resolution sweep
    sweep = []
    for gamma in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0):
        cs = nx.community.louvain_communities(
            G, weight="weight", resolution=gamma, seed=args.seed
        )
        m = evaluate(G, [set(c) for c in cs], people, comp_lab, house_lab)
        sweep.append({"resolution": gamma, **m})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(out / "louvain_resolution_sweep.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        sweep["resolution"], sweep["NMI_vs_families"], "o-", label="NMI vs families"
    )
    ax.plot(
        sweep["resolution"], sweep["NMI_vs_households"], "s-", label="NMI vs households"
    )
    ax.plot(sweep["resolution"], sweep["modularity"], "^-", label="modularity (γ=res)")
    ax2 = ax.twinx()
    ax2.plot(
        sweep["resolution"],
        sweep["communities"],
        "k--",
        alpha=0.5,
        label="#communities",
    )
    ax2.set_ylabel("#communities")
    ax.set(
        xscale="log",
        xlabel="Louvain resolution γ",
        title="Resolution sweep: from families to households",
    )
    ax.legend(frameon=False, fontsize=8)
    save(fig, out / "louvain_resolution_sweep.png")

    # ------------------------------------------------------------------ analysis questions
    _common.section("Do communities correspond to family units? How many generations?")
    analysis = {}
    for name in (
        "Louvain (full graph)",
        "Label propagation (full graph)",
        "Louvain (parent+spouse backbone)",
    ):
        comms = runs[name][1]
        desc = describe_communities(comms, comp_lab, gen, dag, nfs)
        desc.to_csv(
            out
            / f"communities_{name.split()[0].lower()}_{'backbone' if 'backbone' in name else 'full'}.csv",
            index=False,
        )
        lab = to_labels(comms)
        nf_intact = (
            np.mean(
                [len({lab[p] for p in f["parents"] + f["children"]}) == 1 for f in nfs]
            )
            if nfs
            else 0
        )
        analysis[name] = {
            "communities": len(comms),
            "share_with_family_purity_1": float((desc["family_purity"] == 1).mean()),
            "communities_per_family": float(len(comms) / len(comps)),
            "generations_spanned_mean": float(desc["generations_spanned"].mean()),
            "generations_spanned_distribution": dict(
                Counter(desc["generations_spanned"])
            ),
            "nuclear_families_kept_intact": float(nf_intact),
            "community_types": dict(Counter(desc["type"])),
        }
        print(f"\n{name}")
        for k, v in analysis[name].items():
            print(f"  {k:36s} {v}")

    fig, ax = plt.subplots(figsize=(7, 4))
    for name in (
        "Louvain (full graph)",
        "Label propagation (full graph)",
        "Louvain (parent+spouse backbone)",
    ):
        d = analysis[name]["generations_spanned_distribution"]
        ks = sorted(d)
        ax.plot(ks, [d[k] / sum(d.values()) for k in ks], "o-", label=name)
    ax.set(
        xlabel="generations within a community",
        ylabel="share of communities",
        title="Generations per community",
    )
    ax.legend(frameon=False, fontsize=8)
    save(fig, out / "generations_per_community.png")

    # ------------------------------------------------------------------ bridges
    _common.section("Bridge individuals")
    louvain = runs["Louvain (full graph)"][1]
    lab = to_labels(louvain)
    pc = participation_coefficient(G, lab)
    btw = nx.betweenness_centrality(G)
    bb_btw = nx.betweenness_centrality(backbone)
    arts = set(nx.articulation_points(backbone))
    cross = {n: sum(1 for m in G[n] if lab[m] != lab[n]) for n in G}
    family_top_gen = {p: min(gen[q] for q in c) for c in comps for p in c}
    bridges = pd.DataFrame(
        {
            "participation_coef": pc,
            "cross_community_links": cross,
            "communities_reached": {
                n: len({lab[m] for m in G[n]} | {lab[n]}) for n in G
            },
            "betweenness": btw,
            "backbone_betweenness": bb_btw,
            "backbone_articulation_point": {n: n in arts for n in G},
            "generation": gen,
            "gender": gender,
            "married_in": {
                n: dag.in_degree(n) == 0 and gen[n] != family_top_gen[n] for n in G
            },
            "has_children": {n: dag.out_degree(n) > 0 for n in G},
            "has_parents": {n: dag.in_degree(n) > 0 for n in G},
        }
    )
    bridges["bridge_score"] = (
        bridges["participation_coef"].rank(pct=True)
        + bridges["backbone_betweenness"].rank(pct=True)
    ) / 2
    bridges = bridges.sort_values("bridge_score", ascending=False)
    bridges.to_csv(out / "bridge_candidates.csv")
    print(bridges.head(15).round(3).to_string())
    top = bridges.head(max(5, len(bridges) // 20))
    print("\nProfile of top-5% bridges vs everyone:")
    prof = pd.DataFrame(
        {
            "bridges": top[["has_parents", "has_children", "married_in"]].mean(),
            "everyone": bridges[["has_parents", "has_children", "married_in"]].mean(),
        }
    )
    prof.loc["mean_generation"] = [
        top["generation"].mean(),
        bridges["generation"].mean(),
    ]
    print(prof.round(3).to_string())
    analysis["bridge_profile"] = prof.round(4).to_dict()
    analysis["articulation_points_in_backbone"] = len(arts)

    # visualise one family coloured by Louvain community, bridges highlighted
    sizes = sorted(range(len(comps)), key=lambda i: -len(comps[i]))
    fam_nodes = comps[sizes[0]]
    H = G.subgraph(fam_nodes)
    cmap = plt.get_cmap("tab20")
    local = {c: i for i, c in enumerate(sorted({lab[n] for n in fam_nodes}))}
    colors = {n: cmap(local[lab[n]] % 20) for n in fam_nodes}
    bs = bridges.loc[list(fam_nodes), "bridge_score"]
    fig, ax = plt.subplots(figsize=(15, 7.5))
    draw_family(
        ax,
        H,
        dag,
        gen,
        gender,
        node_values=((bs - bs.min()) / (bs.max() - bs.min() + 1e-9)).to_dict(),
        node_colors=colors,
        title=f"Largest family ({len(fam_nodes)} people): colour = Louvain community, "
        f"size = bridge score",
    )
    save(fig, out / "family_communities.png")

    # ------------------------------------------------------------------ relatedness metric
    _common.section("Relatedness metric (KCR) validation")
    rel = Relatedness(dag, community=lab)
    pair_rel = {}
    for h, r, t in kg.as_tuples():
        pair_rel.setdefault((h, t), r)
    rows = []
    for (h, t), r in pair_rel.items():
        s = rel.score(h, t)
        rows.append({"relation": r, "hops": 1, **s})
    # pairs in the same family with no direct triple
    rng = np.random.default_rng(args.seed)
    for comp in comps:
        comp = list(comp)
        if len(comp) < 2:
            continue
        for _ in range(min(50, len(comp) ** 2)):
            a, b = rng.choice(comp, 2, replace=False)
            if (a, b) not in pair_rel and (b, a) not in pair_rel:
                rows.append(
                    {
                        "relation": "(no direct triple, same family)",
                        "hops": nx.shortest_path_length(G, a, b),
                        **rel.score(a, b),
                    }
                )
    sc = pd.DataFrame(rows)
    table = (
        sc.groupby("relation")[
            ["kcr", "consanguinity", "affinal", "same_community", "hops"]
        ]
        .mean()
        .sort_values("kcr", ascending=False)
    )
    table["pairs"] = sc.groupby("relation").size()
    table.to_csv(out / "relatedness_by_relation.csv")
    print(table.round(4).to_string())

    order = table.index.tolist()
    fig, ax = plt.subplots(figsize=(9, max(4, 0.3 * len(order))))
    sns.boxplot(
        data=sc, y="relation", x="kcr", order=order, ax=ax, color="#a1d99b", fliersize=1
    )
    ax.set(
        title="KCR score by relationship (hop count would be 1 for every direct triple)",
        xlabel="KCR",
    )
    save(fig, out / "relatedness_by_relation.png")

    example = max(people, key=lambda p: G.degree(p))
    closest = rel.closest_relatives(
        example, nx.node_connected_component(G, example), k=10
    )
    print(f"\nClosest relatives of {example}:")
    for other, s in closest:
        rs = [r for (h, t), r in pair_rel.items() if h == example and t == other]
        print(f"  {other:18s} KCR={s:.3f}  stated relation: {rs[0] if rs else '-'}")
    analysis["example_closest_relatives"] = {example: closest}

    _common.dump_json({"metrics": results, "analysis": analysis}, out / "summary.json")
    print(f"\nSaved outputs to {out}")


if __name__ == "__main__":
    main()
