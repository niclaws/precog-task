"""Task 4: Link prediction on MetaFam - KG embeddings (TransE/DistMult/ComplEx/RotatE) and R-GCN.

Train on train.txt (minus a small validation split for early stopping), evaluate on test.txt
with filtered ranking (head + tail queries): MRR, Hits@1/3/10. Also reports a rule-based
baseline built from Task 3 rules, to show how much of the test set is logically implied.

Run:  python scripts/task4_link_prediction.py --data-dir data
      python scripts/task4_link_prediction.py --models TransE RotatE --epochs 200
"""

from __future__ import annotations

import json

import _common
import numpy as np
import pandas as pd
import torch

from metafam.data import KG, load_triples
from metafam.kge import MODELS
from metafam.kge import train_kge
from metafam.linkpred import build_data, evaluate_ranking, per_relation_mrr
from metafam.plotting import plt, save
from metafam.rgcn import RGCN, train_rgcn
from metafam.rules import RuleMiner


class RuleScorer:
    """Score (x, r, z) by the best confidence among mined rules for r whose body holds on (x, z)."""

    def __init__(
        self,
        kg_train: KG,
        data,
        relations: list[str],
        min_conf: float = 0.3,
        top_k: int = 50,
    ):
        miner = RuleMiner(kg_train)
        rules = miner.mine(max_len=2, min_support=3, min_conf=min_conf)
        N = data.num_entities
        self.matrices = {}
        self.rules_used = {}
        for rel in relations:
            if rel not in data.rel2id:
                continue
            S = torch.zeros(N, N)
            chosen = [r for r in rules if r.head == rel][:top_k]
            self.rules_used[rel] = [str(r) for r in chosen[:5]]
            for rule in chosen:
                for x, z in miner.body_pairs(rule.body, rule.gender):
                    if x in data.ent2id and z in data.ent2id:
                        i, j = data.ent2id[x], data.ent2id[z]
                        S[i, j] = max(S[i, j].item(), rule.confidence)
            self.matrices[data.rel2id[rel]] = S
        self.N = N

    def score_tails(self, h, r):
        return torch.stack(
            [
                self.matrices.get(ri, torch.zeros(self.N, self.N))[hi]
                for hi, ri in zip(h.tolist(), r.tolist())
            ]
        )

    def score_heads(self, r, t):
        return torch.stack(
            [
                self.matrices.get(ri, torch.zeros(self.N, self.N))[:, ti]
                for ri, ti in zip(r.tolist(), t.tolist())
            ]
        )


def main():
    ap = _common.parser(__doc__)
    ap.add_argument(
        "--models",
        nargs="+",
        default=["TransE", "DistMult", "ComplEx", "RotatE", "RGCN"],
    )
    ap.add_argument("--dim", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--rgcn-epochs", type=int, default=400)
    ap.add_argument("--valid-frac", type=float, default=0.05)
    ap.add_argument("--no-rule-baseline", action="store_true")
    args = ap.parse_args()
    out = _common.out_dir(args.out, "task4")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_df = load_triples(f"{args.data_dir}/train.txt")
    test_df = load_triples(f"{args.data_dir}/test.txt")
    data = build_data(train_df, test_df, valid_frac=args.valid_frac, seed=args.seed)
    id2rel = {i: r for r, i in data.rel2id.items()}

    _common.section("Data")
    test_rels = test_df["relation"].value_counts()
    unseen_rels = [r for r in test_rels.index if r not in data.rel2id]
    print(
        f"entities={data.num_entities} relations={data.num_relations} train={len(data.train)} "
        f"valid={len(data.valid)} test={len(data.test)} (dropped {len(data.dropped_test)} test triples "
        f"with entities/relations unseen in train)"
    )
    print("test relations:", test_rels.to_dict())
    if unseen_rels:
        print(
            f"WARNING: test relations never seen in train: {unseen_rels} - no embedding can be learned for them"
        )
    overlap = len(
        set(map(tuple, test_df.values.tolist()))
        & set(map(tuple, train_df.values.tolist()))
    )
    print(f"test triples also present in train (leakage check): {overlap}")

    results, histories, per_rel = {}, {}, {}
    eval_triples = data.test

    for name in args.models:
        _common.section(f"Training {name}")
        if name == "RGCN":
            model = RGCN(data.num_entities, data.num_relations, dim=min(args.dim, 100))
            hist = train_rgcn(model, data, epochs=args.rgcn_epochs, seed=args.seed)
            model.set_eval_graph(
                torch.cat([data.train, data.valid])
            )  # use every known fact at test time
        else:
            cls = MODELS[name]
            kw = {"gamma": 12.0 if name in ("TransE", "RotatE") else 1.0}
            model = cls(
                data.num_entities,
                data.num_relations,
                args.dim // (2 if name in ("ComplEx", "RotatE") else 1),
                **kw,
            )
            lr = 1e-3 if name in ("TransE", "RotatE") else 5e-3
            hist = train_kge(model, data, epochs=args.epochs, lr=lr, seed=args.seed)
            model.eval()
        histories[name] = hist
        metrics = evaluate_ranking(
            model.score_tails, model.score_heads, eval_triples, data
        )
        metrics["train_seconds"] = hist["train_seconds"]
        metrics["best_val_MRR"] = hist["best_val_mrr"]
        results[name] = metrics
        per_rel[name] = per_relation_mrr(
            model.score_tails, model.score_heads, eval_triples, data, id2rel
        )
        print(
            f"TEST {name}: "
            + "  ".join(
                f"{k}={v:.4f}" for k, v in metrics.items() if k != "train_seconds"
            )
        )

    if not args.no_rule_baseline:
        _common.section("Rule-based baseline (Task 3 rules)")
        train_kg = KG(train_df)
        scorer = RuleScorer(train_kg, data, list(test_rels.index))
        for rel, rs in scorer.rules_used.items():
            print(f"{rel}: top rules -> {rs[:3]}")
        metrics = evaluate_ranking(
            scorer.score_tails, scorer.score_heads, eval_triples, data
        )
        results["Rules (Task 3)"] = metrics
        per_rel["Rules (Task 3)"] = per_relation_mrr(
            scorer.score_tails, scorer.score_heads, eval_triples, data, id2rel
        )
        print("TEST rules: " + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        print(
            "note: rules read the full train.txt (incl. the validation split), like a reasoner would"
        )

    # random baseline (expected MRR under uniform ranking)
    N = data.num_entities
    results["Random (expected)"] = {
        "MRR": float(np.mean(1 / np.arange(1, N + 1))),
        "Hits@1": 1 / N,
        "Hits@3": 3 / N,
        "Hits@10": 10 / N,
        "MR": (N + 1) / 2,
    }

    _common.section("Test results (filtered, head+tail)")
    res = pd.DataFrame(results).T[
        ["MRR", "Hits@1", "Hits@3", "Hits@10", "MR"]
        + [
            c
            for c in ("tail_MRR", "head_MRR", "best_val_MRR", "train_seconds")
            if c in pd.DataFrame(results).T
        ]
    ]
    res.to_csv(out / "link_prediction_results.csv")
    print(res.round(4).to_string())
    pr = pd.DataFrame(per_rel)
    pr.to_csv(out / "per_relation_mrr.csv")
    print("\nPer-relation test MRR:\n" + pr.round(4).to_string())
    (out / "histories.json").write_text(
        json.dumps(histories, indent=1), encoding="utf-8"
    )

    # ------------------------------------------------------------------ plots
    trained = [m for m in args.models if m in histories]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for m in trained:
        h = histories[m]
        axes[0].plot(range(1, len(h["epoch_loss"]) + 1), h["epoch_loss"], label=m)
        axes[1].plot(h["val_epochs"], h["val_mrr"], "o-", ms=3, label=m)
    axes[0].set(title="Training loss", xlabel="epoch", ylabel="loss", yscale="log")
    axes[1].set(title="Validation MRR (filtered)", xlabel="epoch", ylabel="MRR")
    for ax in axes:
        ax.legend(frameon=False)
    save(fig, out / "training_curves.png")

    fig, axes = plt.subplots(
        1, len(trained), figsize=(4 * len(trained), 3.4), squeeze=False
    )
    for ax, m in zip(axes[0], trained):
        ax.plot(histories[m]["epoch_loss"], color="#4c72b0")
        ax.set(title=f"{m} loss", xlabel="epoch")
    save(fig, out / "loss_per_model.png")

    plot = res.drop(index=[i for i in res.index if i.startswith("Random")])[
        ["MRR", "Hits@1", "Hits@3", "Hits@10"]
    ]
    fig, ax = plt.subplots(figsize=(9, 4))
    plot.plot.bar(ax=ax, rot=0)
    ax.set(title="Test link prediction (filtered)", ylim=(0, 1))
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, out / "test_metrics.png")
    print(f"\nSaved outputs to {out}")


if __name__ == "__main__":
    main()
