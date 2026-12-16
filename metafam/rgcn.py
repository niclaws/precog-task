"""R-GCN (Schlichtkrull et al., 2018) for link prediction, in plain PyTorch.

Encoder: relational graph convolution with basis decomposition
    h_i' = σ( W_0 h_i + Σ_r Σ_{j ∈ N_r(i)} (1 / c_{i,r}) W_r h_j ),   W_r = Σ_b a_{rb} V_b
over the training graph with inverse relations added (2R edge types).
Decoder (edge scoring function): DistMult  f(h, r, t) = <e_h, R_r, e_t>.

To stop the encoder from simply "seeing" the edge it must predict, each training
step removes the batch's positive edges (both directions) from the message-passing graph.
"""

from __future__ import annotations

import copy
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .linkpred import LinkPredData, evaluate_ranking
from .kge import corrupt


class RGCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_edge_types: int, num_bases: int):
        super().__init__()
        self.bases = nn.Parameter(torch.empty(num_bases, in_dim, out_dim))
        self.coeff = nn.Parameter(torch.empty(num_edge_types, num_bases))
        self.self_loop = nn.Linear(in_dim, out_dim)
        nn.init.xavier_uniform_(self.bases)
        nn.init.xavier_uniform_(self.coeff)

    def forward(self, x, src, dst, etype, norm):
        xb = torch.einsum("ni,bio->nbo", x, self.bases)  # [N, B, out]
        msg = (self.coeff[etype].unsqueeze(-1) * xb[src]).sum(1)  # [E, out]
        msg = msg * norm.unsqueeze(-1)
        agg = torch.zeros(x.shape[0], msg.shape[1], device=x.device).index_add_(
            0, dst, msg
        )
        return agg + self.self_loop(x)


class RGCN(nn.Module):
    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        dim: int = 100,
        num_bases: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_relations = num_relations
        self.emb = nn.Embedding(num_entities, dim)
        self.layers = nn.ModuleList(
            [
                RGCNLayer(dim, dim, 2 * num_relations, num_bases)
                for _ in range(num_layers)
            ]
        )
        self.rel = nn.Parameter(torch.empty(num_relations, dim))
        self.dropout = dropout
        nn.init.xavier_uniform_(self.emb.weight)
        nn.init.xavier_uniform_(self.rel)
        self._cache = None

    @staticmethod
    def graph_from(triples: torch.Tensor, num_relations: int):
        h, r, t = triples[:, 0], triples[:, 1], triples[:, 2]
        src = torch.cat([h, t])
        dst = torch.cat([t, h])
        etype = torch.cat([r, r + num_relations])
        # normalisation 1/c_{i,r}: in-degree of the destination per edge type
        key = dst * (2 * num_relations) + etype
        _, inv, counts = torch.unique(key, return_inverse=True, return_counts=True)
        norm = 1.0 / counts[inv].float()
        return src, dst, etype, norm

    def encode(self, graph):
        src, dst, etype, norm = graph
        x = self.emb.weight
        for i, layer in enumerate(self.layers):
            x = layer(x, src, dst, etype, norm)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, self.dropout, self.training)
        return x

    @staticmethod
    def decode(eh, r, et):
        return (eh * r * et).sum(-1)

    # ---- full-ranking interface (uses cached encoding of the full training graph)
    def set_eval_graph(self, triples: torch.Tensor):
        self.eval()
        with torch.no_grad():
            self._cache = self.encode(self.graph_from(triples, self.num_relations))

    def score_tails(self, h_idx, r_idx):
        x = self._cache
        return (x[h_idx] * self.rel[r_idx]) @ x.T

    def score_heads(self, r_idx, t_idx):
        x = self._cache
        return (x[t_idx] * self.rel[r_idx]) @ x.T


def train_rgcn(
    model: RGCN,
    data: LinkPredData,
    epochs: int = 400,
    batch_size: int = 4096,
    lr: float = 1e-2,
    negatives: int = 10,
    reg: float = 1e-2,
    eval_every: int = 20,
    patience: int = 5,
    seed: int = 0,
    log=print,
) -> dict:
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = {"epoch_loss": [], "val_epochs": [], "val_mrr": []}
    best, best_state, bad = -1.0, None, 0
    n = len(data.train)
    # each step predicts a chunk of edges from a graph made of the *other* edges;
    # chunks are capped at 25% of the graph so message passing keeps most of the structure
    step = max(1, min(batch_size, n // 4))
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, step):
            idx = perm[i : i + step]
            keep = torch.ones(n, dtype=torch.bool)
            keep[idx] = False
            graph = model.graph_from(data.train[keep], model.num_relations)
            x = model.encode(graph)
            pos = data.train[idx]
            neg, _ = corrupt(pos, data.num_entities, negatives)
            ps = model.decode(x[pos[:, 0]], model.rel[pos[:, 1]], x[pos[:, 2]])
            ns = model.decode(x[neg[..., 0]], model.rel[neg[..., 1]], x[neg[..., 2]])
            logits = torch.cat([ps, ns.flatten()])
            labels = torch.cat([torch.ones_like(ps), torch.zeros(ns.numel())])
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss = loss + reg * (
                x[pos[:, 0]].pow(2).mean()
                + x[pos[:, 2]].pow(2).mean()
                + model.rel.pow(2).mean()
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        hist["epoch_loss"].append(total / n)
        if epoch % eval_every == 0 or epoch == epochs:
            model.set_eval_graph(data.train)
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
    model.set_eval_graph(data.train)
    hist["best_val_mrr"] = best
    hist["train_seconds"] = time.time() - t0
    return hist
