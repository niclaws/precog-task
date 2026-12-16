"""Task 1: Dataset exploration and graph-theoretic analysis of MetaFam.

Outputs (outputs/task1/): summary.json, CSV tables and PNG figures.
Run:  python scripts/task1_eda.py --data-dir data
"""

from __future__ import annotations

from collections import Counter

import _common
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

from metafam.data import load_kg, relation_gender, relation_generation_offset
from metafam.graph import (
    assign_generations,
    families,
    multidigraph,
    nuclear_families,
    parent_dag,
    spouse_pairs,
    undirected_graph,
)
from metafam.plotting import GENDER_COLORS, draw_family, plt, save


def relation_category(r: str) -> str:
    off = relation_generation_offset(r)
    low = r.lower()
    if any(w in low for w in ("mother", "father", "son", "daughter")):
        return "lineal (ancestor/descendant)"
    if any(w in low for w in ("sister", "brother", "sibling")):
        return "sibling"
    if "cousin" in low:
        return "cousin"
    if any(w in low for w in ("aunt", "uncle", "niece", "nephew")):
        return "collateral (aunt/uncle/niece/nephew)"
    return "other" if off is None else "other (gen offset known)"


def per_family_metrics(
    G: nx.Graph, dag: nx.DiGraph, gen: dict, comps: list[set]
) -> pd.DataFrame:
    rows = []
    for i, comp in enumerate(comps):
        H = G.subgraph(comp)
        n = H.number_of_nodes()
        parentless = [p for p in comp if dag.in_degree(p) == 0]
        top = min(gen[p] for p in comp)
        rows.append(
            {
                "family": i,
                "people": n,
                "edges": H.number_of_edges(),
                "density": nx.density(H) if n > 1 else 0.0,
                "diameter": nx.diameter(H) if n > 1 else 0,
                "avg_shortest_path": (
                    nx.average_shortest_path_length(H) if n > 1 else 0.0
                ),
                "avg_clustering": nx.average_clustering(H),
                "transitivity": nx.transitivity(H),
                "generations": len({gen[p] for p in comp}),
                "founders": sum(1 for p in parentless if gen[p] == top),
                "married_in": sum(1 for p in parentless if gen[p] != top),
                "female": None,  # filled by caller
            }
        )
    return pd.DataFrame(rows)


def per_family_centralities(G: nx.Graph, comps: list[set]) -> dict[str, dict]:
    """Eigenvector centrality is only meaningful per connected component."""
    eig, close = {}, {}
    for comp in comps:
        H = G.subgraph(comp)
        if len(comp) == 1:
            eig.update({n: 0.0 for n in comp})
            close.update({n: 0.0 for n in comp})
            continue
        eig.update(nx.eigenvector_centrality_numpy(H, weight=None))
        close.update(nx.closeness_centrality(H))
    return {"eigenvector": eig, "closeness": close}


def main():
    args = _common.parser(__doc__).parse_args()
    out = _common.out_dir(args.out, "task1")
    kg = load_kg(args.data_dir, "train")
    df = kg.triples
    summary: dict = {}

    # ------------------------------------------------------------------ basic statistics
    _common.section("Basic statistics")
    n_dup = int(df.duplicated().sum())
    people, rels = kg.entities, kg.relations
    summary["triples"] = len(df)
    summary["duplicate_triples"] = n_dup
    summary["people"] = len(people)
    summary["relation_types"] = len(rels)
    summary["self_loops"] = int((df["head"] == df["tail"]).sum())
    print(
        f"triples={len(df)}  duplicates={n_dup}  people={len(people)}  relation types={len(rels)}"
    )

    rel_counts = df["relation"].value_counts()
    rel_table = pd.DataFrame(
        {
            "count": rel_counts,
            "share": (rel_counts / len(df)).round(4),
            "head_gender": [relation_gender(r) for r in rel_counts.index],
            "generation_offset": [
                relation_generation_offset(r) for r in rel_counts.index
            ],
            "category": [relation_category(r) for r in rel_counts.index],
        }
    )
    # cardinality: average #tails per head and #heads per tail (1-1, 1-N, N-1, N-N)
    tph = df.groupby(["relation", "head"]).size().groupby("relation").mean()
    hpt = df.groupby(["relation", "tail"]).size().groupby("relation").mean()
    rel_table["tails_per_head"] = tph.round(2)
    rel_table["heads_per_tail"] = hpt.round(2)
    rel_table["mapping"] = [
        f"{'N' if hpt[r] > 1.5 else '1'}-{'N' if tph[r] > 1.5 else '1'}"
        for r in rel_table.index
    ]
    rel_table.to_csv(out / "relation_stats.csv")
    print(rel_table.to_string())

    fig, ax = plt.subplots(figsize=(9, max(4, 0.28 * len(rel_table))))
    cats = sorted(rel_table["category"].unique())
    palette = dict(zip(cats, sns.color_palette("Set2", len(cats))))
    ax.barh(
        rel_table.index[::-1],
        rel_table["count"][::-1],
        color=[palette[c] for c in rel_table["category"][::-1]],
    )
    for c in cats:
        ax.bar(0, 0, color=palette[c], label=c)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_xlabel("number of triples")
    ax.set_title("Relation type distribution (train)")
    save(fig, out / "relation_distribution.png")

    # ------------------------------------------------------------------ gender
    gender, votes = kg.infer_gender()
    conflicts = {p: dict(c) for p, c in votes.items() if len(c) > 1}
    g_counts = Counter(gender.values())
    summary["gender_counts"] = dict(g_counts)
    summary["gender_conflicts"] = len(conflicts)
    print(f"gender: {dict(g_counts)}  conflicting people: {len(conflicts)}")

    # ------------------------------------------------------------------ graph-level structure
    _common.section("Graph structure")
    MG = multidigraph(kg)
    G = undirected_graph(kg)
    dag = parent_dag(kg)
    comps = families(G)
    gen, violations = assign_generations(kg)
    summary.update(
        {
            "directed_multigraph_edges": MG.number_of_edges(),
            "undirected_pairs": G.number_of_edges(),
            "density_undirected": nx.density(G),
            "avg_degree_undirected": 2 * G.number_of_edges() / G.number_of_nodes(),
            "avg_clustering": nx.average_clustering(G),
            "transitivity": nx.transitivity(G),
            "connected_components": len(comps),
            "component_sizes": Counter(len(c) for c in comps),
            "largest_component": len(comps[0]),
            "isolated_people": sum(1 for c in comps if len(c) == 1),
            "generation_constraint_violations": violations,
            "is_parent_graph_acyclic": nx.is_directed_acyclic_graph(dag),
        }
    )
    largest = G.subgraph(comps[0])
    summary["diameter_largest_component"] = nx.diameter(largest)
    summary["avg_path_length_largest_component"] = nx.average_shortest_path_length(
        largest
    )
    # reciprocity: how often the inverse fact is also stated (e.g. motherOf <-> daughterOf)
    pairs = set(zip(df["head"], df["tail"]))
    summary["pair_reciprocity"] = sum((t, h) in pairs for h, t in pairs) / len(pairs)
    for k in (
        "density_undirected",
        "avg_degree_undirected",
        "avg_clustering",
        "transitivity",
        "connected_components",
        "largest_component",
        "diameter_largest_component",
        "avg_path_length_largest_component",
        "pair_reciprocity",
        "generation_constraint_violations",
    ):
        print(f"{k:38s} {summary[k]}")

    fam = per_family_metrics(G, dag, gen, comps)
    fam["female"] = [sum(gender[p] == "F" for p in c) for c in comps]
    fam.to_csv(out / "family_metrics.csv", index=False)
    print("\nPer-family metrics (describe):")
    print(fam.drop(columns="family").describe().round(3).to_string())

    # ------------------------------------------------------------------ genealogy: generations, couples
    _common.section("Genealogy")
    n_parents = Counter(dag.in_degree(p) for p in people)
    nf = nuclear_families(dag)
    kids_per_family = Counter(len(f["children"]) for f in nf)
    couples = spouse_pairs(dag)
    gen_counts = Counter(gen.values())
    summary.update(
        {
            "people_by_number_of_known_parents": dict(n_parents),
            "nuclear_families": len(nf),
            "couples": len(couples),
            "children_per_nuclear_family": dict(sorted(kids_per_family.items())),
            "people_per_generation": dict(sorted(gen_counts.items())),
            "generations_per_family": dict(Counter(fam["generations"])),
        }
    )
    for k in (
        "people_by_number_of_known_parents",
        "nuclear_families",
        "couples",
        "children_per_nuclear_family",
        "people_per_generation",
        "generations_per_family",
    ):
        print(f"{k:38s} {summary[k]}")

    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    deg = pd.Series(dict(G.degree()))
    axes[0].hist(deg, bins=30, color="#4c72b0")
    axes[0].set(
        title="Degree distribution (undirected)",
        xlabel="distinct relatives linked",
        ylabel="people",
    )
    axes[1].bar(list(gen_counts), [gen_counts[g] for g in gen_counts], color="#55a868")
    axes[1].set(title="People per generation", xlabel="generation (0 = oldest)")
    axes[2].hist([len(c) for c in comps], bins=20, color="#c44e52")
    axes[2].set(title="Family (component) sizes", xlabel="people")
    axes[3].bar(
        [str(k) for k in sorted(kids_per_family)],
        [kids_per_family[k] for k in sorted(kids_per_family)],
        color="#8172b2",
    )
    axes[3].set(title="Children per couple", xlabel="children")
    save(fig, out / "distributions.png")

    # ------------------------------------------------------------------ centrality & important people
    _common.section("Centrality / important family members")
    backbone = nx.Graph()  # genealogical backbone: parent-child + spouse links only
    backbone.add_nodes_from(people)
    backbone.add_edges_from(dag.to_undirected().edges)
    backbone.add_edges_from(tuple(c) for c in couples)
    pc = per_family_centralities(G, comps)
    cent = pd.DataFrame(
        {
            "degree": nx.degree_centrality(G),
            "betweenness_full": nx.betweenness_centrality(G),
            "closeness": pc["closeness"],
            "eigenvector": pc["eigenvector"],
            "pagerank": nx.pagerank(G),
            "betweenness_backbone": nx.betweenness_centrality(backbone),
            "descendants": {p: len(nx.descendants(dag, p)) for p in people},
            "ancestors": {p: len(nx.ancestors(dag, p)) for p in people},
        }
    )
    cent["generation"] = pd.Series(gen)
    cent["gender"] = pd.Series(gender)
    family_top_gen = {p: min(gen[q] for q in c) for c in comps for p in c}
    cent["married_in"] = [
        dag.in_degree(p) == 0 and gen[p] != family_top_gen[p] for p in cent.index
    ]
    cent.to_csv(out / "centralities.csv")
    for col in (
        "degree",
        "betweenness_full",
        "betweenness_backbone",
        "eigenvector",
        "pagerank",
        "descendants",
    ):
        top = cent.sort_values(col, ascending=False).head(5)
        print(f"\nTop-5 by {col}:")
        print(
            top[[col, "generation", "gender", "married_in", "descendants"]]
            .round(4)
            .to_string()
        )

    num_cols = [
        "degree",
        "betweenness_full",
        "closeness",
        "eigenvector",
        "pagerank",
        "betweenness_backbone",
        "descendants",
        "ancestors",
        "generation",
    ]
    corr = cent[num_cols].astype(float).corr(method="spearman")
    corr.to_csv(out / "centrality_spearman.csv")
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        ax=ax,
        cbar_kws={"shrink": 0.7},
    )
    ax.set_title("Spearman correlation between centralities")
    save(fig, out / "centrality_correlation.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, col in zip(axes, ("degree", "betweenness_backbone", "descendants")):
        sns.boxplot(
            data=cent, x="generation", y=col, ax=ax, color="#9ecae1", fliersize=2
        )
        ax.set_title(f"{col} by generation")
    save(fig, out / "centrality_by_generation.png")

    by_gen = cent.groupby("generation")[num_cols[:-1]].mean().round(4)
    by_gen.to_csv(out / "centrality_by_generation.csv")
    print("\nMean centrality by generation:\n" + by_gen.to_string())
    print(
        "\nMarried-in vs blood relatives (mean):\n"
        + cent.groupby("married_in")[num_cols[:-1]].mean().round(4).to_string()
    )

    # ------------------------------------------------------------------ visualisations of one family
    fam_idx = int(
        fam["people"].sub(fam["people"].median()).abs().idxmin()
    )  # a typical family
    nodes = comps[fam_idx]
    H = G.subgraph(nodes)
    fig, ax = plt.subplots(figsize=(14, 7))
    draw_family(
        ax,
        H,
        dag,
        gen,
        gender,
        title=f"Family #{fam_idx}: {len(nodes)} people - rows are generations, arrows parent->child, "
        f"faint lines = other kinship triples",
    )
    for g, c in GENDER_COLORS.items():
        ax.scatter(
            [], [], color=c, label={"F": "female", "M": "male", "U": "unknown"}[g]
        )
    ax.legend(frameon=False, loc="upper right")
    save(fig, out / "family_tree.png")

    bb = cent.loc[list(nodes), "betweenness_backbone"]
    norm = (
        (bb / bb.max()).fillna(0).to_dict() if bb.max() > 0 else {n: 0 for n in nodes}
    )
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(14, 7))
    draw_family(
        ax,
        H,
        dag,
        gen,
        gender,
        node_values=norm,
        node_colors={n: cmap(norm[n]) for n in nodes},
        title=f"Family #{fam_idx}: node size/colour = backbone betweenness (who holds the tree together)",
    )
    save(fig, out / "family_tree_betweenness.png")

    # whole graph overview (components drawn side by side)
    fig, ax = plt.subplots(figsize=(14, 10))
    pos = nx.spring_layout(G, seed=args.seed, k=0.15)
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.03)
    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_size=12,
        node_color=[
            plt.get_cmap("plasma")(gen[n] / max(max(gen.values()), 1)) for n in G
        ],
    )
    ax.set_title(
        "Whole MetaFam graph (colour = generation); each cluster is one family"
    )
    ax.axis("off")
    save(fig, out / "whole_graph.png")

    # sanity check of generation assignment per relation
    off_check = []
    for r in rels:
        off = relation_generation_offset(r)
        sub = df[df["relation"] == r]
        diffs = Counter(gen[t] - gen[h] for h, t in zip(sub["head"], sub["tail"]))
        off_check.append(
            {"relation": r, "expected_offset": off, "observed_offsets": dict(diffs)}
        )
    pd.DataFrame(off_check).to_csv(out / "generation_offset_check.csv", index=False)

    summary["top_people"] = {
        col: cent[col].sort_values(ascending=False).head(10).round(4).to_dict()
        for col in (
            "degree",
            "betweenness_full",
            "betweenness_backbone",
            "pagerank",
            "descendants",
        )
    }
    _common.dump_json(summary, out / "summary.json")
    print(f"\nSaved outputs to {out}")


if __name__ == "__main__":
    main()
