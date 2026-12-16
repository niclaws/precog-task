"""Shared plotting helpers (consistent style across tasks)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402

GENDER_COLORS = {"F": "#d6604d", "M": "#4393c3", "U": "#bababa"}
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "font.size": 10,
    }
)


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def generation_layout(
    nodes, generation: dict[str, int], dag: nx.DiGraph | None = None
) -> dict:
    """Place people in rows by generation; order each row so children sit under parents."""
    rows: dict[int, list[str]] = {}
    for n in nodes:
        rows.setdefault(generation[n], []).append(n)
    pos: dict[str, tuple[float, float]] = {}
    for g in sorted(rows):
        members = rows[g]

        def key(n):
            if dag is not None:
                xs = [pos[p][0] for p in dag.predecessors(n) if p in pos]
                if xs:
                    return sum(xs) / len(xs)
            return float("inf")

        members.sort(key=lambda n: (key(n), n))
        # keep couples adjacent: place parentless people next to their co-parent
        if dag is not None:
            ordered: list[str] = []
            for n in members:
                if n in ordered:
                    continue
                ordered.append(n)
                for child in dag.successors(n):
                    for co in dag.predecessors(child):
                        if co != n and co in members and co not in ordered:
                            ordered.append(co)
            members = ordered
        for i, n in enumerate(members):  # centred rows, constant spacing
            pos[n] = (i - (len(members) - 1) / 2, -g)
    return pos


def draw_family(
    ax,
    G: nx.Graph,
    dag: nx.DiGraph,
    generation: dict,
    gender: dict,
    node_values: dict | None = None,
    node_colors: dict | None = None,
    title: str = "",
):
    """Hierarchical family drawing: parent edges solid, other kinship edges faint."""
    nodes = list(G.nodes)
    pos = generation_layout(nodes, generation, dag)
    other = [
        (u, v) for u, v in G.edges if not (dag.has_edge(u, v) or dag.has_edge(v, u))
    ]
    parent = [(u, v) for u, v in dag.edges if u in G and v in G]
    nx.draw_networkx_edges(
        G, pos, edgelist=other, ax=ax, alpha=0.06, edge_color="#555555"
    )
    nx.draw_networkx_edges(
        dag.subgraph(nodes),
        pos,
        edgelist=parent,
        ax=ax,
        edge_color="#333333",
        width=1.3,
        arrows=True,
        arrowsize=8,
    )
    colors = [
        node_colors[n] if node_colors else GENDER_COLORS.get(gender.get(n, "U"))
        for n in nodes
    ]
    sizes = [80 + 900 * node_values[n] for n in nodes] if node_values else 260
    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=nodes,
        ax=ax,
        node_color=colors,
        node_size=sizes,
        edgecolors="white",
        linewidths=0.8,
    )
    nx.draw_networkx_labels(G, pos, labels={n: n for n in nodes}, ax=ax, font_size=6)
    gens = sorted({generation[n] for n in nodes})
    ax.set_yticks([-g for g in gens], [f"Gen {g}" for g in gens])
    ax.tick_params(left=False, bottom=False, labelbottom=False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title)
