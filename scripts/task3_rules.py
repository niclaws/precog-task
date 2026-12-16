"""Task 3: Rule mining - discover logical rules with support, confidence and examples.

Run:  python scripts/task3_rules.py --data-dir data
"""

from __future__ import annotations

import _common
import pandas as pd
import seaborn as sns

from metafam.data import CHILD_RELATIONS, PARENT_RELATIONS, load_kg
from metafam.plotting import plt, save
from metafam.rules import RuleMiner

# (body path from X to Z, head, gender constraint on X); "r^-1" walks r backwards
HYPOTHESES = [
    (
        ("motherOf", "fatherOf"),
        "grandmotherOf",
        None,
    ),  # example from the task statement
    (("motherOf", "motherOf"), "grandmotherOf", None),
    (("fatherOf", "motherOf"), "grandfatherOf", None),
    (
        ("daughterOf^-1",),
        "motherOf",
        "F",
    ),  # daughterOf(Z,X) ∧ female(X) ⇒ motherOf(X,Z)
    (("sonOf^-1",), "fatherOf", "M"),
    (("motherOf^-1",), "daughterOf", "F"),
    (("sisterOf^-1",), "sisterOf", "F"),  # symmetry needs gender
    (("sisterOf^-1",), "brotherOf", "M"),
    (("sisterOf", "motherOf"), "auntOf", None),
    (("brotherOf", "fatherOf"), "uncleOf", None),
    (("daughterOf", "sisterOf"), "nieceOf", None),
    (("daughterOf", "motherOf"), "sisterOf", None),
    (("motherOf", "motherOf", "motherOf"), "greatGrandmotherOf", None),
    (("daughterOf", "sisterOf", "motherOf"), "girlCousinOf", None),
    (("girlCousinOf", "motherOf"), "secondAuntOf", None),
    (("auntOf", "motherOf"), "greatAuntOf", None),
    (("grandmotherOf", "fatherOf"), "greatGrandmotherOf", None),
]


def pick_showcase(rules, n_per_kind: int = 4):
    """A diverse set: best rules of each kind, at most one per head relation within a kind."""
    picked, seen = [], set()
    kinds = ["inverse", "implication", "horn (len 2)", "horn (len 3)"]
    for kind in kinds:
        for gendered in (False, True):
            count = 0
            for r in rules:
                if (
                    r.kind != kind
                    or bool(r.gender) != gendered
                    or (kind, gendered, r.head) in seen
                ):
                    continue
                if (
                    r.uses_head_relation
                ):  # prefer rules that *define* the head from other relations
                    continue
                seen.add((kind, gendered, r.head))
                picked.append(r)
                count += 1
                if count >= (n_per_kind if not gendered else 2):
                    break
    return picked


def main():
    ap = _common.parser(__doc__)
    ap.add_argument("--min-support", type=int, default=5)
    ap.add_argument("--min-conf", type=float, default=0.1)
    ap.add_argument(
        "--max-len",
        type=int,
        default=3,
        help="3 = also mine length-3 rules over parent relations",
    )
    args = ap.parse_args()
    out = _common.out_dir(args.out, "task3")
    kg = load_kg(args.data_dir, "train")
    miner = RuleMiner(kg)

    lineal = [r for r in miner.relations if r in PARENT_RELATIONS | CHILD_RELATIONS]
    _common.section(
        f"Mining rules (max length {args.max_len}; length-3 restricted to {lineal})"
    )
    rules = miner.mine(
        max_len=args.max_len,
        len3_relations=lineal or None,
        min_support=args.min_support,
        min_conf=args.min_conf,
    )
    table = pd.DataFrame([r.as_row() for r in rules])
    table.to_csv(out / "all_rules.csv", index=False)
    print(
        f"{len(rules)} rules with support >= {args.min_support} and confidence >= {args.min_conf}"
    )
    print(
        table.groupby("kind")
        .agg(
            rules=("rule", "size"),
            mean_conf=("confidence", "mean"),
            perfect=("confidence", lambda c: int((c >= 0.999).sum())),
        )
        .to_string()
    )

    # best rule per head relation -> which relations are fully derivable from *other* relations?
    defining = table[~table["uses_head_relation"]]
    best = (
        defining.sort_values(["confidence", "support"], ascending=False)
        .groupby("head")
        .head(1)
    )
    best = best.sort_values("confidence", ascending=False)
    best.to_csv(out / "best_rule_per_relation.csv", index=False)
    print("\nBest rule for each head relation:")
    print(
        best[["head", "rule", "support", "confidence", "pca_confidence"]].to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------ hypothesis-driven checks
    _common.section("Hand-written genealogical hypotheses")
    hyp_rows = []
    for body, head, gender in HYPOTHESES:
        if (
            not all(b.replace("^-1", "") in miner.relations for b in body)
            or head not in miner.relations
        ):
            continue
        r = miner.evaluate(body, head, gender)
        hyp_rows.append(
            r.as_row() | {"example": (miner.ground_examples(r, 1) or ["-"])[0]}
        )
    hyp = pd.DataFrame(hyp_rows)
    if len(hyp):
        hyp.to_csv(out / "hypothesis_rules.csv", index=False)
        print(
            hyp[
                ["rule", "support", "body_size", "confidence", "pca_confidence"]
            ].to_string(index=False)
        )

    # ------------------------------------------------------------------ showcase with examples
    _common.section("Showcase rules with examples")
    lines = [
        "# Discovered rules (MetaFam train)\n",
        f"Mined {len(rules)} rules (support ≥ {args.min_support}, confidence ≥ {args.min_conf}).\n",
    ]
    showcase = pick_showcase(rules)
    for i, r in enumerate(showcase, 1):
        ex = miner.ground_examples(r, 3)
        cex = miner.counterexamples(r, 2) if r.confidence < 1 else []
        block = [
            f"## Rule {i} ({r.kind}{', gendered' if r.gender else ''})",
            f"`{r}`",
            "",
            f"- support = {r.support}, body size = {r.body_size}, confidence = {r.confidence:.3f}, "
            f"PCA confidence = {r.pca_confidence:.3f}, head coverage = {r.head_coverage:.3f}",
            "- examples:",
        ] + [f"  - {e}" for e in ex]
        if cex:
            block += ["- where it fails:"] + [f"  - {c}" for c in cex]
        print("\n".join(block) + "\n")
        lines += block + [""]

    # informative failures: high support rules that are NOT reliable (why?)
    lines.append("## Plausible-looking rules that do not hold reliably\n")
    weak = [
        r
        for r in rules
        if 0.1 <= r.confidence <= 0.7 and len(r.body) <= 2 and not r.gender
    ]
    weak.sort(key=lambda r: -r.support)
    print("Plausible but unreliable rules:")
    for r in weak[:5]:
        msg = f"- `{r}`  support={r.support}, conf={r.confidence:.3f}, pca={r.pca_confidence:.3f}"
        print(msg)
        lines.append(msg)
        for c in miner.counterexamples(r, 1):
            lines.append(f"  - e.g. {c}")
    (out / "rules_report.md").write_text("\n".join(lines), encoding="utf-8")

    # ------------------------------------------------------------------ plots
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        data=table,
        x="support",
        y="confidence",
        hue="kind",
        style="kind",
        ax=ax,
        alpha=0.7,
        s=25,
    )
    ax.set(xscale="log", title="Mined rules: support vs confidence")
    save(fig, out / "rules_support_confidence.png")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(
        data=table, x="confidence", hue="kind", multiple="stack", bins=20, ax=ax
    )
    ax.set_title("Confidence distribution of mined rules")
    save(fig, out / "rules_confidence_hist.png")

    _common.dump_json(
        {
            "n_rules": len(rules),
            "showcase": [
                r.as_row() | {"examples": miner.ground_examples(r, 3)} for r in showcase
            ],
        },
        out / "summary.json",
    )
    print(f"\nSaved outputs to {out}")


if __name__ == "__main__":
    main()
