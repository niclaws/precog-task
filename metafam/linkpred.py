"""Link-prediction data handling and filtered ranking evaluation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch


@dataclass
class LinkPredData:
    ent2id: dict[str, int]
    rel2id: dict[str, int]
    train: torch.Tensor  # [n, 3] (h, r, t) ids
    valid: torch.Tensor
    test: torch.Tensor
    dropped_test: pd.DataFrame  # test triples with an entity/relation unseen in train
    true_tails: dict  # (h, r) -> set(t) over train+valid+test, for filtering
    true_heads: dict  # (r, t) -> set(h)

    @property
    def num_entities(self) -> int:
        return len(self.ent2id)

    @property
    def num_relations(self) -> int:
        return len(self.rel2id)


def build_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    valid_frac: float = 0.05,
    seed: int = 0,
) -> LinkPredData:
    train_df = train_df.drop_duplicates()
    ents = sorted(set(train_df["head"]) | set(train_df["tail"]))
    rels = sorted(train_df["relation"].unique())
    ent2id = {e: i for i, e in enumerate(ents)}
    rel2id = {r: i for i, r in enumerate(rels)}

    seen = (
        test_df["head"].isin(ent2id)
        & test_df["tail"].isin(ent2id)
        & test_df["relation"].isin(rel2id)
    )
    dropped = test_df[~seen]
    test_df = test_df[seen]

    def encode(df):
        if len(df) == 0:
            return torch.zeros((0, 3), dtype=torch.long)
        return torch.tensor(
            np.stack(
                [
                    df["head"].map(ent2id),
                    df["relation"].map(rel2id),
                    df["tail"].map(ent2id),
                ],
                axis=1,
            ),
            dtype=torch.long,
        )

    all_train = encode(train_df)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(all_train))
    n_valid = int(len(all_train) * valid_frac)
    valid, train = all_train[perm[:n_valid]], all_train[perm[n_valid:]]
    test = encode(test_df)

    true_tails, true_heads = defaultdict(set), defaultdict(set)
    for h, r, t in torch.cat([all_train, test]).tolist():
        true_tails[(h, r)].add(t)
        true_heads[(r, t)].add(h)
    return LinkPredData(
        ent2id, rel2id, train, valid, test, dropped, dict(true_tails), dict(true_heads)
    )


def _ranks(
    scores: torch.Tensor, targets: torch.Tensor, filters: list[set]
) -> torch.Tensor:
    """Tie-aware filtered rank: 1 + #higher + #equal/2 (other true answers removed)."""
    scores = scores.clone().float()
    target_scores = scores[torch.arange(len(targets)), targets].clone()
    for i, known in enumerate(filters):
        idx = [k for k in known if k != targets[i].item()]
        if idx:
            scores[i, idx] = -torch.inf
    higher = (scores > target_scores[:, None]).sum(1)
    equal = (scores == target_scores[:, None]).sum(1) - 1
    return 1 + higher.float() + equal.float() / 2


@torch.no_grad()
def evaluate_ranking(
    score_tails,
    score_heads,
    triples: torch.Tensor,
    data: LinkPredData,
    batch_size: int = 256,
) -> dict:
    """score_tails(h, r) -> [B, N];  score_heads(r, t) -> [B, N]. Returns MRR / Hits@k (both directions)."""
    ranks_t, ranks_h = [], []
    for i in range(0, len(triples), batch_size):
        b = triples[i : i + batch_size]
        h, r, t = b[:, 0], b[:, 1], b[:, 2]
        ranks_t.append(
            _ranks(
                score_tails(h, r),
                t,
                [data.true_tails[(x, y)] for x, y in zip(h.tolist(), r.tolist())],
            )
        )
        ranks_h.append(
            _ranks(
                score_heads(r, t),
                h,
                [data.true_heads[(y, z)] for y, z in zip(r.tolist(), t.tolist())],
            )
        )
    if not ranks_t:
        return {"MRR": 0.0, "Hits@1": 0.0, "Hits@3": 0.0, "Hits@10": 0.0, "MR": 0.0}
    rt, rh = torch.cat(ranks_t), torch.cat(ranks_h)
    ranks = torch.cat([rt, rh])

    def summarise(x):
        return {
            "MRR": (1 / x).mean().item(),
            "Hits@1": (x <= 1).float().mean().item(),
            "Hits@3": (x <= 3).float().mean().item(),
            "Hits@10": (x <= 10).float().mean().item(),
            "MR": x.mean().item(),
        }

    out = summarise(ranks)
    out["tail_MRR"] = summarise(rt)["MRR"]
    out["head_MRR"] = summarise(rh)["MRR"]
    return out


def per_relation_mrr(
    score_tails, score_heads, triples, data, id2rel
) -> dict[str, float]:
    res = {}
    for r in triples[:, 1].unique().tolist():
        sub = triples[triples[:, 1] == r]
        res[id2rel[r]] = evaluate_ranking(score_tails, score_heads, sub, data)["MRR"]
    return res
