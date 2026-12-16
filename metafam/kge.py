"""Knowledge-graph embedding models (TransE, DistMult, ComplEx, RotatE) and a shared trainer.

All models expose ``score(h, r, t)`` (higher = more plausible) on broadcastable
embedding tensors, plus ``score_tails`` / ``score_heads`` against all entities.
Training uses negative sampling with the self-adversarial loss of RotatE
(Sun et al., 2019).
"""

from __future__ import annotations

import copy
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .linkpred import LinkPredData, evaluate_ranking


class KGEModel(nn.Module):
    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        dim: int,
        ent_mult: int = 1,
        rel_mult: int = 1,
        gamma: float = 12.0,
    ):
        super().__init__()
        self.gamma = gamma
        self.dim = dim
        self.ent = nn.Embedding(num_entities, dim * ent_mult)
        self.rel = nn.Embedding(num_relations, dim * rel_mult)
        bound = (gamma + 2.0) / dim  # RotatE-style init range
        nn.init.uniform_(self.ent.weight, -bound, bound)
        nn.init.uniform_(self.rel.weight, -bound, bound)

    def score(self, h, r, t):  # pragma: no cover - abstract
        raise NotImplementedError

    def triple_score(self, h_idx, r_idx, t_idx):
        return self.score(self.ent(h_idx), self.rel(r_idx), self.ent(t_idx))

    def score_tails(self, h_idx, r_idx):
        return self.score(
            self.ent(h_idx)[:, None], self.rel(r_idx)[:, None], self.ent.weight[None]
        )

    def score_heads(self, r_idx, t_idx):
        return self.score(
            self.ent.weight[None], self.rel(r_idx)[:, None], self.ent(t_idx)[:, None]
        )

    def regularization(self) -> torch.Tensor:
        return torch.zeros(())


class TransE(KGEModel):
    """h + r ≈ t ;  score = gamma - ||h + r - t||_1"""

    def score(self, h, r, t):
        return self.gamma - (h + r - t).abs().sum(-1)


class DistMult(KGEModel):
    """score = <h, r, t>  (symmetric: cannot tell motherOf from daughterOf direction)"""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        nn.init.xavier_uniform_(self.ent.weight)
        nn.init.xavier_uniform_(self.rel.weight)

    def score(self, h, r, t):
        return (h * r * t).sum(-1)

    def regularization(self):
        return self.ent.weight.pow(2).mean() + self.rel.weight.pow(2).mean()


class ComplEx(KGEModel):
    """score = Re(<h, r, conj(t)>) - handles asymmetric relations."""

    def __init__(self, num_entities, num_relations, dim, **kw):
        super().__init__(num_entities, num_relations, dim, ent_mult=2, rel_mult=2, **kw)
        nn.init.xavier_uniform_(self.ent.weight)
        nn.init.xavier_uniform_(self.rel.weight)

    def score(self, h, r, t):
        hr, hi = h.chunk(2, -1)
        rr, ri = r.chunk(2, -1)
        tr, ti = t.chunk(2, -1)
        return (hr * rr * tr + hi * rr * ti + hr * ri * ti - hi * ri * tr).sum(-1)

    def regularization(self):
        return self.ent.weight.pow(2).mean() + self.rel.weight.pow(2).mean()


class RotatE(KGEModel):
    """t ≈ h ∘ r with |r_i| = 1 in complex space: models inversion and composition."""

    def __init__(self, num_entities, num_relations, dim, **kw):
        super().__init__(num_entities, num_relations, dim, ent_mult=2, rel_mult=1, **kw)
        self.embedding_range = (self.gamma + 2.0) / dim

    def score(self, h, r, t):
        hr, hi = h.chunk(2, -1)
        tr, ti = t.chunk(2, -1)
        phase = r / (self.embedding_range / math.pi)
        rr, ri = torch.cos(phase), torch.sin(phase)
        re = hr * rr - hi * ri - tr
        im = hr * ri + hi * rr - ti
        return self.gamma - torch.sqrt(re**2 + im**2 + 1e-9).sum(-1)


MODELS = {"TransE": TransE, "DistMult": DistMult, "ComplEx": ComplEx, "RotatE": RotatE}


def corrupt(
    batch: torch.Tensor, num_entities: int, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """k negatives per positive; half replace the head, half the tail. Returns (neg [B,k,3], is_head [B,k])."""
    B = len(batch)
    neg = batch[:, None, :].repeat(1, k, 1)
    rand = torch.randint(num_entities, (B, k))
    is_head = torch.rand(B, k) < 0.5
    neg[..., 0] = torch.where(is_head, rand, neg[..., 0])
    neg[..., 2] = torch.where(is_head, neg[..., 2], rand)
    return neg, is_head


def self_adversarial_loss(
    pos: torch.Tensor, neg: torch.Tensor, temperature: float
) -> torch.Tensor:
    weights = (
        F.softmax(neg * temperature, dim=-1).detach()
        if temperature > 0
        else torch.full_like(neg, 1 / neg.shape[-1])
    )
    return (-F.logsigmoid(pos) - (weights * F.logsigmoid(-neg)).sum(-1)).mean()


def train_kge(
    model: KGEModel,
    data: LinkPredData,
    epochs: int = 300,
    batch_size: int = 1024,
    lr: float = 1e-3,
    negatives: int = 64,
    adv_temperature: float = 1.0,
    reg: float = 1e-4,
    eval_every: int = 10,
    patience: int = 5,
    seed: int = 0,
    log=print,
) -> dict:
    """Train with early stopping on validation MRR; restores the best weights."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = {"epoch_loss": [], "val_epochs": [], "val_mrr": []}
    best, best_state, bad = -1.0, None, 0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(data.train))
        total = 0.0
        for i in range(0, len(perm), batch_size):
            b = data.train[perm[i : i + batch_size]]
            neg, _ = corrupt(b, data.num_entities, negatives)
            pos_s = model.triple_score(b[:, 0], b[:, 1], b[:, 2])
            neg_s = model.triple_score(neg[..., 0], neg[..., 1], neg[..., 2])
            loss = (
                self_adversarial_loss(pos_s, neg_s, adv_temperature)
                + reg * model.regularization()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        hist["epoch_loss"].append(total / len(data.train))
        if epoch % eval_every == 0 or epoch == epochs:
            model.eval()
            metric_set = data.valid if len(data.valid) else data.train[:1000]
            mrr = evaluate_ranking(
                model.score_tails, model.score_heads, metric_set, data
            )["MRR"]
            hist["val_epochs"].append(epoch)
            hist["val_mrr"].append(mrr)
            log(
                f"  epoch {epoch:4d}  loss {hist['epoch_loss'][-1]:.4f}  val MRR {mrr:.4f}  ({time.time() - t0:.0f}s)"
            )
            if mrr > best:
                best, best_state, bad = mrr, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    log(f"  early stop at epoch {epoch} (best val MRR {best:.4f})")
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    hist["best_val_mrr"] = best
    hist["train_seconds"] = time.time() - t0
    return hist
