#!/usr/bin/env bash
# =============================================================================
#  MetaFam (Precog task 2026) - setup + run everything
# =============================================================================
#
#  HOW TO USE
#  ----------
#  1. Download train.txt and test.txt from the dataset link in
#     "Precog Task Document 2026.pdf" and put them here:
#         data/train.txt
#         data/test.txt
#  2. Open bash shell in this folder.
#  3. Run:
#         bash run_all.sh              # setup + tests + all 4 tasks
#     Or one step at a time:
#         bash run_all.sh setup        # install packages into conda env college-python-3.11
#         bash run_all.sh test         # unit tests
#         bash run_all.sh demo         # all tasks on synthetic data (no download needed)
#         bash run_all.sh task1        # EDA                -> outputs/task1/
#         bash run_all.sh task2        # communities        -> outputs/task2/
#         bash run_all.sh task3        # rule mining        -> outputs/task3/
#         bash run_all.sh task4        # link prediction    -> outputs/task4/  (CPU, ~10-30 min)
#         bash run_all.sh task4-quick  # link prediction with fewer epochs (smoke run)
#         bash run_all.sh notebooks    # open Jupyter on notebooks/
#  4. Results: CSV / JSON / PNG files in outputs/taskN/, and logs in outputs/logs/.
#     Write your qualitative observations in the last cell of each notebook.
#
#  The script activates the conda environment "college-python-3.11" itself
#  (no need to run `conda activate` first). Use another env with CONDA_ENV=name.
#
#  Settings you can override with environment variables:
#     CONDA_ENV=college-python-3.11  DATA_DIR=data  OUT_DIR=outputs  SEED=42
#     EPOCHS=300  RGCN_EPOCHS=400
#     e.g.  EPOCHS=150 bash run_all.sh task4
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

DATA_DIR="${DATA_DIR:-data}"
OUT_DIR="${OUT_DIR:-outputs}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-300}"
RGCN_EPOCHS="${RGCN_EPOCHS:-400}"
export PYTHONUTF8=1   # rule strings use logic symbols (∧, ⇒)

CONDA_ENV="${CONDA_ENV:-college-python-3.11}"

log() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
die() { printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- conda activation
# `conda activate` only works after loading conda's shell hook into this script.
activate_env() {
  set +u  # conda's activation scripts reference unset variables
  conda activate "$CONDA_ENV" || die "could not activate conda env '$CONDA_ENV' (list envs: conda env list)"
  set -u
  PY="python"
  echo "Using conda env '$CONDA_ENV': $(command -v python) ($(python --version 2>&1))"
}
activate_env

setup() {
  log "Installing packages into conda env '$CONDA_ENV' (CPU build of PyTorch)"
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
}

need_packages() {  # check the env has the packages; tell the user to run setup if not
  "$PY" -c "import networkx, torch, seaborn, sklearn" 2>/dev/null \
    || die "packages missing in conda env '$CONDA_ENV' - run: bash run_all.sh setup"
}

need_data() {
  [ -f "$DATA_DIR/train.txt" ] || die "$DATA_DIR/train.txt missing - download it from the link in the task PDF"
  [ -f "$DATA_DIR/test.txt" ]  || die "$DATA_DIR/test.txt missing - download it from the link in the task PDF"
  echo "train.txt: $(wc -l < "$DATA_DIR/train.txt") lines | test.txt: $(wc -l < "$DATA_DIR/test.txt") lines"
}

run_task() {  # run_task <name> <script> [extra args...]
  local name="$1" script="$2"; shift 2
  mkdir -p "$OUT_DIR/logs"
  log "$name  (log: $OUT_DIR/logs/$name.log)"
  "$PY" "scripts/$script" --data-dir "$DATA_DIR" --out "$OUT_DIR" --seed "$SEED" "$@" 2>&1 | tee "$OUT_DIR/logs/$name.log"
}

task1() { need_packages; need_data; run_task task1 task1_eda.py; }
task2() { need_packages; need_data; run_task task2 task2_communities.py; }
task3() { need_packages; need_data; run_task task3 task3_rules.py; }
task4() { need_packages; need_data; run_task task4 task4_link_prediction.py --epochs "$EPOCHS" --rgcn-epochs "$RGCN_EPOCHS"; }
task4_quick() { need_packages; need_data; run_task task4 task4_link_prediction.py --epochs 50 --rgcn-epochs 60; }

tests() { need_packages; log "Unit tests"; "$PY" -m pytest -q tests; }

demo() {
  need_packages
  log "Generating synthetic MetaFam-like data in tests/fixtures/synthetic"
  "$PY" -m metafam.synthetic --out tests/fixtures/synthetic --families 8
  DATA_DIR=tests/fixtures/synthetic OUT_DIR=outputs_synthetic
  run_task task1 task1_eda.py
  run_task task2 task2_communities.py
  run_task task3 task3_rules.py
  run_task task4 task4_link_prediction.py --epochs 50 --rgcn-epochs 60
  log "Demo outputs in outputs_synthetic/ (synthetic data - numbers are not meaningful)"
}

notebooks() { need_packages; log "Starting Jupyter (Ctrl+C to stop)"; "$PY" -m jupyter notebook notebooks/; }

all() {
  "$PY" -c "import networkx, torch, seaborn, sklearn" 2>/dev/null || setup
  tests
  task1; task2; task3; task4
  log "Done. Results in $OUT_DIR/task1 .. $OUT_DIR/task4, logs in $OUT_DIR/logs"
}

case "${1:-all}" in
  setup) setup ;;
  test|tests) tests ;;
  demo) demo ;;
  task1) task1 ;;
  task2) task2 ;;
  task3) task3 ;;
  task4) task4 ;;
  task4-quick) task4_quick ;;
  notebooks) notebooks ;;
  all) all ;;
  -h|--help|help) sed -n "2,/^set -euo/p" "$0" | grep "^#" ;;
  *) die "unknown step '$1' (try: bash run_all.sh help)" ;;
esac
