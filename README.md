# MetaFam: family knowledge-graph analysis (Precog task 2026)

Code for all four tasks in *Precog Task Document 2026.pdf*: EDA, family clusters, rule mining and link prediction.

## Setup (conda env `college-python-3.11`)

The easy way is `run_all.sh`. It activates the conda env by itself:

```bash
bash run_all.sh setup   # install requirements.txt into college-python-3.11
bash run_all.sh         # tests + Tasks 1-4 (see `bash run_all.sh help`)
```

To do it by hand:

```bash
conda activate college-python-3.11
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Download `train.txt` and `test.txt` from the dataset link in the task PDF and put them in `data/`:

```
data/train.txt     # e.g. "olivia0 sisterOf selina10"
data/test.txt      # e.g. "katharina1 motherOf olivia0"
```

## Run (inside the activated env)

```bash
python scripts/task1_eda.py              # -> outputs/task1/
python scripts/task2_communities.py      # -> outputs/task2/
python scripts/task3_rules.py            # -> outputs/task3/
python scripts/task4_link_prediction.py  # -> outputs/task4/  (CPU, roughly 10-30 min)
```

Every script accepts `--data-dir` and `--out`, and `--seed` for reproducibility. Task 4 also accepts `--models TransE RotatE RGCN`, `--epochs` and `--dim`.
The notebooks in `notebooks/` run the matching script and then display its tables and figures. Write your observations in the last cell of each notebook.

There's no real data in the repo yet, so you can try the pipeline on a synthetic MetaFam-like dataset:

```bash
python -m metafam.synthetic --out tests/fixtures/synthetic
python scripts/task1_eda.py --data-dir tests/fixtures/synthetic --out outputs_synthetic
python -m pytest -q tests
```

## Layout

| Path | What it does |
|---|---|
| `metafam/data.py` | Loads triples. Infers gender from relation names (`sisterOf` means the head is female) and the generation offset of each relation (`grandmotherOf` = +2). Extracts parent edges. |
| `metafam/graph.py` | Builds multigraph, undirected and parent-DAG views. Assigns generations by propagating constraints, which places married-in spouses correctly. Finds nuclear families and couples. |
| `metafam/relatedness.py` | The KCR relatedness metric (Task 2.4). |
| `metafam/rules.py` | AMIE-style path-rule miner: inverse rules, length-2 and length-3 Horn rules and gender-conditioned rules. Reports support, confidence, PCA confidence, head coverage and grounded examples. |
| `metafam/kge.py` | TransE, DistMult, ComplEx and RotatE, trained with self-adversarial negative sampling and early stopping. |
| `metafam/rgcn.py` | R-GCN encoder written in plain PyTorch (basis decomposition, inverse edges) with a DistMult edge-scoring decoder. |
| `metafam/linkpred.py` | Train/valid/test split and filtered, tie-aware ranking: MRR, Hits@1/3/10 and MR for head and tail queries. |
| `metafam/synthetic.py` | Synthetic pedigree generator used by the tests. |
| `scripts/task*.py` | One script per task. Each writes CSV, JSON and PNG files to `outputs/taskN/`. |

## Method notes

**Task 1**
- Computes relation frequencies with categories and 1-1/1-N/N-N cardinality, gender inference, and families (connected components) with per-family density, diameter, path length and clustering.
- Generations come from an offset-constraint BFS. Every relation such as `motherOf` (+1) or `girlCousinOf` (0) is a constraint, and violations are counted as a consistency check.
- "Important" people are measured several ways: degree, closeness, eigenvector and PageRank on the full graph; betweenness on the full graph and on the **genealogical backbone** (parent–child and spouse edges only); and descendant count. The script plots how these correlate and how they vary by generation, and compares married-in people with blood relatives.

**Task 2**
- Runs Louvain, Label Propagation and Greedy/CNM on the full kinship graph, plus Louvain on the backbone. A resolution sweep shows the move from family-level to household-level clusters.
- Each partition is scored by modularity, coverage, performance and conductance, and by NMI/ARI against two references: families (components) and nuclear households.
- For each community it reports family purity, how many generations it spans, how many nuclear families stay intact, and how many couples are split across a boundary.
- Bridges are scored by participation coefficient, backbone betweenness and articulation points, and their profile is compared with everyone else.
- **KCR relatedness** = coefficient of relationship (Σ over lowest common ancestors of ½^(d₁+d₂)) + λ·in-law kinship (applied only to non-blood pairs) + γ·same-community bonus. Hop count is a poor measure here because most relatives are joined by a *direct* edge, so grandmother and second cousin are both 1 hop away. The validation table shows KCR orders siblings/parents > grandparents/aunts > cousins > second cousins.

**Task 3**
- Rules are paths from X to Z that may walk an atom backwards (`r^-1`). Bodies of length 3 must be simple paths with no person revisited, so a path can't loop back and trivially imply its own head.
- The script reports every mined rule, the best rule that *defines* each relation from other relations, a set of hand-written genealogical hypotheses (including the PDF's grandmother rule), showcase rules with grounded examples and counterexamples, and plausible-looking rules that turn out unreliable.
- Gender-conditioned rules such as `daughterOf(Z,X) ∧ female(X) ⇒ motherOf(X,Z)` are needed because relation names carry gender.

**Task 4**
- Before training, the script prints which test relations are missing from train, how many test entities are unseen, and how many test triples leak from train.
- It evaluates TransE, DistMult, ComplEx, RotatE and R-GCN+DistMult with filtered ranking against train+test facts. It also runs a **rule-based baseline** that reuses the Task 3 rules, which shows how much of the test set follows logically from train, and a random baseline.
- Plots: training loss, validation MRR, and test metrics.