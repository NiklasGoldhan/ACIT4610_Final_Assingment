# Part B: Continuous Function Optimization with the Bees Algorithm

Minimizes Sphere, Rosenbrock, Rastrigin, and Ackley at `D = 10` and `D = 30` with the
Bees Algorithm: 10 runs per case (80 runs total), 30,000 evaluations per run.

- **Python & Dependencies:** `Python >= 3.13`, `numpy==2.5.4`, `matplotlib==3.11.2`
  (defined in [`pyproject.toml`](../../pyproject.toml), exact versions pinned in
  [`uv.lock`](../../uv.lock)). Run everything with [uv](https://docs.astral.sh/uv/).
- **BA settings:** [`bench.py`](bench.py); the settings used for the
  saved results are also recorded in [`results/config.json`](results/config.json).
- **Seeds:** generated from `master_seed = 42` in `bench.py`; every run's seed
  is listed below and in [`results/runs.csv`](results/runs.csv).

## Benchmark Functions & Source URLs

All formulas follow Surjanovic and Bingham's Simon Fraser University (SFU) Virtual Library of Simulation Experiments (<https://www.sfu.ca/~ssurjano/>) and are implemented directly in [`functions.py`](functions.py):

| Function | Bounds (`x_i`) | Global Minimum | SFU Source URL |
| :--- | :--- | :--- | :--- |
| Sphere | `[-5.12, 5.12]` | `f(0) = 0` | <https://www.sfu.ca/~ssurjano/spheref.html> |
| Rosenbrock | `[-5, 10]` | `f(1) = 0` | <https://www.sfu.ca/~ssurjano/rosen.html> |
| Rastrigin | `[-5.12, 5.12]` | `f(0) = 0` | <https://www.sfu.ca/~ssurjano/rastr.html> |
| Ackley | `[-32.768, 32.768]` | `f(0) = 0` | <https://www.sfu.ca/~ssurjano/ackley.html> |

## Commands

Run from this folder (`BA/PartB/`).

### With `uv` (installs the locked versions automatically)

```bash
# Check each function at its minimizer and one other point
uv run check_functions.py

# Single run (example: sphere, D=10, seed=383329928)
uv run python -c '
from functions import sphere
from algorithm import ba_function

x, fx = ba_function(sphere, dim=10, bounds=(-5.12, 5.12), ns=13, ne=3, nb=6, nre=9, nrb=6, ngh=0.1, stlim=20, shrink_factor=0.95, max_evals=30_000, seed=383329928)
print(f"sphere | D=10 | seed=383329928 | best_fx={fx:.6e}")
'

# Full experiment set (80 runs), writes to results/
uv run bench.py
```

### Without `uv` (Python 3.13+, versions from `uv.lock`)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install numpy==2.5.4 matplotlib==3.11.2

python check_functions.py
python bench.py
```

## Output ([`results/`](results/))

- `config.json`: exact BA and benchmark settings used
- `summary.csv`: per case, the summary table (function, dimension, initial mean, best, mean, std, mean runtime)
- `runs.csv`: per run, the seed, initial best, final best, best vector, evaluations, and runtime
- `best_so_far.csv`: one row per evaluation where the best-so-far value improved
- `rastrigin_convergence.png`, `final_boxplots_d30.png`: the required plots

## Use of AI

AI assistance was used for supporting scripts and documentation, and all AI-generated sections are marked in the source files:
- [`check_functions.py`](check_functions.py): AI-generated and verified against SFU formulas.
- [`experiment.py`](experiment.py): `run_one` and `run_all` scaffolding adapted with AI assistance from an earlier implementation.
- [`record.py`](record.py): CSV output and plotting utilities mostly AI-generated with manual edits.
- `README.md`: documentation expanded and formatted with AI assistance.
