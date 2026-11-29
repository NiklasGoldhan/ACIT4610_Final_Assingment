# Discrete Route Planning: Travelling Salesman Problem (TSP) with Bees Algorithm (Part A)

## Setup

- **Python:** `>= 3.13`
- **Dependencies & versions (pinned in [`../../uv.lock`](../../uv.lock) and [`../../pyproject.toml`](../../pyproject.toml)):**
  - `numpy==2.5.4`
  - `matplotlib==3.11.2`
  - `pandas==3.1.1` (used by `visualization.py`, also listed in [`BA/Part_A/requirements.txt`](requirements.txt))

> **Important:** All commands below must be executed from the **repository root** (`ACIT4610_Final_Assingment/`), because `experiments.py` and `visualization.py` use relative paths starting with `BA/Part_A/`.

For `uv`:
```bash
uv sync
```

For `pip`:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy==2.5.4 matplotlib==3.11.2 pandas==3.1.1
```

## Datasets & Source URLs

All six decompressed TSPLIB instances are stored in `BA/Part_A/data/`:

- **TSPLIB Home:** <https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/>
- **Reference Optimal Tour Lengths:** <https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/TSP-BEST.html>
- **TSPLIB 95 Documentation (File Format & EUC_2D Rule):** <https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/tsp95.pdf>

| Instance | Local Path | Cities (`n`) | Distance Type | Optimum (`L*`) | Source URL |
| :--- | :--- | ---: | :--- | ---: | :--- |
| `eil51` | `BA/Part_A/data/eil51.tsp` | 51 | `EUC_2D` | 426 | <https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/eil51.tsp.gz> |
| `berlin52` | `BA/Part_A/data/berlin52.tsp` | 52 | `EUC_2D` | 7,542 | <https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/berlin52.tsp.gz> |
| `st70` | `BA/Part_A/data/st70.tsp` | 70 | `EUC_2D` | 675 | <https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/st70.tsp.gz> |
| `eil76` | `BA/Part_A/data/eil76.tsp` | 76 | `EUC_2D` | 538 | <https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/eil76.tsp.gz> |
| `kroA100` | `BA/Part_A/data/kroA100.tsp` | 100 | `EUC_2D` | 21,282 | <https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/kroA100.tsp.gz> |
| `ch150` | `BA/Part_A/data/ch150.tsp` | 150 | `EUC_2D` | 6,528 | <https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/ch150.tsp.gz> |

## Run

Run the full benchmark suite across all 6 TSPLIB instances, both neighborhood operators, and 10 random seeds (120 runs total), followed by automated table and plot generation (from the repository root):

```bash
uv run BA/Part_A/experiments.py
```
OR (with a `pip`-activated environment):
```bash
python BA/Part_A/experiments.py
```

### Single Run & Standalone Plotting

Run a single trial from the **repository root** (example: `berlin52`, Segment Reversal, seed `8`):

```bash
uv run python -c '
import sys, random
sys.path.insert(0, "BA/Part_A")
from tsplib_parser import TSPInstance
from distance import TripEval, create_distance_matrix
from operators import reverse_operator
from bees_algorithm import BeesAlgorithm

random.seed(8)
inst = TSPInstance()
inst.read_file("BA/Part_A/data/berlin52.tsp")
assert inst.validate_dataset_metadata()
ev = TripEval(create_distance_matrix(inst.dataset))
ba = BeesAlgorithm(len(inst.dataset), ev, reverse_operator, 20, 6, 2, 20, 8)
best_trip, best_len, _ = ba.run()
print(f"Optimal: 7542 | Best Found: {best_len} | Gap: {100.0 * (best_len - 7542) / 7542:.2f}% | Evals: {ev.eval_count}")
'
```

Or regenerate the summary tables and plots from saved results (first unzip `BA/Part_A/results/results_detailed_json_zipped.zip` into `BA/Part_A/results/` to extract `results_detailed.json`, or run `experiments.py` above):

```bash
unzip -o BA/Part_A/results/results_detailed_json_zipped.zip -d BA/Part_A/results/
uv run BA/Part_A/visualization.py
# or (with pip environment activated):
python BA/Part_A/visualization.py
```

### Parameters (`experiments.py`)
Configured in `ExperimentConfig` in `BA/Part_A/experiments.py`:
- `max_evals`: `30_000` (maximum objective function evaluations per run budget; strictly terminates at budget)
- `population_size`: `20` (number of scout bees, `ns`)
- `selected_sites`: `6` (number of best sites selected, `nb`)
- `elite_sites`: `2` (number of elite sites among `nb`, `ne`)
- `recruited_elite`: `20` (forager bees recruited per elite site, `nre`)
- `recruited_selected`: `8` (forager bees recruited per remaining `nb - ne` best site, `nrb`)
- `seeds`: `[1, 2, 4, 8, 16, 32, 64, 128, 256, 512]` (10 independent random seeds)
- `instances`: Benchmark TSPLIB instances from `BA/Part_A/data/` (`eil51`, `berlin52`, `st70`, `eil76`, `kroA100`, `ch150`)
- `operators`: Local neighborhood search operators evaluated (`swap`, `reversal`)

### Outputs
- `BA/Part_A/results/results_summary.csv`: Summary metrics for each of the 120 trials (instance, operator, seed, best_length, optimal_length, gap_percent, runtime_seconds, evaluations)
- `BA/Part_A/results/table_summary.csv`: Aggregated summary statistics across 10 seeds (instance, cities, operator, optimum, best, mean, std, mean_gap, mean_runtime)
- `BA/Part_A/results/results_detailed_json_zipped.zip`: Compressed archive of `results_detailed.json` (complete trial records containing evaluation-by-evaluation best-so-far history and best tours; raw JSON omitted from git tracking due to GitHub's 100 MB limit)
- `BA/Part_A/results/convergence_berlin52.png`: Convergence comparison curve for `berlin52` (Evaluations vs. Mean Best-so-Far Tour Length across 10 runs for Swap vs. Reversal with optimal line)
- `BA/Part_A/results/convergence_ch150.png`: Convergence comparison curve for `ch150` (Evaluations vs. Mean Best-so-Far Tour Length across 10 runs for Swap vs. Reversal with optimal line)
- `BA/Part_A/results/best_route_berlin52.png`: 2D closed tour plot of the shortest valid route found for `berlin52` across all runs and operators, labeled with seed, operator, tour length, percentage gap, starting depot, and return leg

### Benchmark Workflow (Pseudocode)

```text
ALGORITHM: RunAllExperiments

1. INITIALIZE CONFIGURATION:
   - Instances   <- [(eil51, 426), (berlin52, 7542), (st70, 675), (eil76, 538), (kroA100, 21282), (ch150, 6528)]
   - Operators   <- [swap, reversal]
   - Seeds       <- [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
   - Parameters  <- ns = 20, nb = 6, ne = 2, nre = 20, nrb = 8, max_evals = 30000
   - Total Runs  <- 120 (6 instances times 2 operators times 10 seeds)

2. EXECUTE EXPERIMENTS:
   FOR each (instance_name, file_path) IN Instances:
       - Parse TSPLIB file and validate metadata (TYPE = TSP, EDGE_WEIGHT_TYPE = EUC_2D, DIMENSION)
       - Compute symmetric Euclidean distance matrix using rounded TSPLIB integer formula:
             d(i, j) <- floor( sqrt( (x_i - x_j)^2 + (y_i - y_j)^2 ) + 0.5 )
       
       FOR each operator IN Operators:
           FOR each seed IN Seeds:
               - Initialize RNG seed <- seed
               - Initialize TripEval with evaluation budget <- 30,000
               - Instantiate BeesAlgorithm(num_cities, evaluator, operator, ns, nb, ne, nre, nrb)
               - Execute BeesAlgorithm to retrieve (best_trip, best_length, history)
               - Calculate Gap(%) <- 100 * (best_length - optimum) / optimum
               - Record runtime, evaluation count, tour length, and gap

3. EXPORT RESULTS & VISUALIZATIONS:
   - Save full evaluation histories -> "results/results_detailed.json"
   - Save individual trial metrics  -> "results/results_summary.csv"
   - Compute aggregated metrics across seeds -> "results/table_summary.csv"
   - Generate convergence curves for berlin52 and ch150
   - Generate closed 2D route map for shortest berlin52 tour across all runs
```

### Algorithm Workflows (Pseudocode)

#### Bees Algorithm for TSP
```text
ALGORITHM: BeesAlgorithm (TSP)

1. INITIALIZATION:
   - Create initial scout population of size ns:
     FOR i FROM 1 TO ns:
         - Generate random permutation with City 1 fixed as start: (city 1, city 2, ..., city n)
         - Evaluate tour length of the permutation using distance matrix (including return leg to City 1)
         - Create Scout Bee(trip = permutation, length = tour_length)
   - Sort population in ascending order of tour length (minimization)

2. SEARCH LOOP (Repeat while evaluation budget < 30,000):
   a. ELITE SITES LOCAL SEARCH:
      - For each of the ne elite sites in the population:
          - Recruit nre forager bees to explore neighborhood:
              FOR j FROM 1 TO nre:
                  - IF budget exhausted, BREAK
                  - Mutate site tour using neighborhood operator (Swap or Reversal)
                  - Evaluate mutant tour length
                  - Keep best solution found in this flower patch
          - Add patch winner to new population

   b. REMAINING SELECTED SITES LOCAL SEARCH:
      - For each of the remaining (nb - ne) best sites:
          - Recruit nrb forager bees to explore neighborhood:
              FOR j FROM 1 TO nrb:
                  - IF budget exhausted, BREAK
                  - Mutate site tour using neighborhood operator (Swap or Reversal)
                  - Evaluate mutant tour length
                  - Keep best solution found in this flower patch
          - Add patch winner to new population

   c. GLOBAL SCOUTING (Random Exploration):
      - For the remaining (ns - nb) bees:
          - Generate new random scout permutation with City 1 fixed
          - Evaluate tour length
          - Add fresh scout bee to new population

   d. POPULATION UPDATE:
      - Replace current population with the ns newly formed bees
      - Sort population by tour length

3. OUTPUT:
   - Return best valid tour found, best tour length, and best-so-far evaluation history
```

#### Neighborhood Operators (Swap & Segment Reversal)
```text
OPERATOR: Swap
1. Input: Tour permutation = (start_city, city_2, ..., city_n)
2. Sample two distinct random indices i, j from range 1 to (num_cities - 1) (leaving start City 1 at index 0 fixed)
3. Swap cities at positions i and j: new_tour[i] <- tour[j], new_tour[j] <- tour[i]
4. Return mutated valid tour

OPERATOR: Segment Reversal (2-opt style)
1. Input: Tour permutation = (start_city, city_2, ..., city_n)
2. Sample two distinct random indices i, j from range 1 to (num_cities - 1) where index i is less than index j (City 1 at index 0 fixed)
3. Reverse the subsequence between i and j: new_tour[i to j] <- reversed segment of tour[i to j]
4. Return mutated valid tour
```

---

## AI Usage Declaration
AI was utilized for documentation, visualization scripts, and benchmark reporting support.
Components that were developed or assisted using AI are detailed below.
They are also clearly marked in the code.
- `BA/Part_A/visualization.py`:
    - Summary table statistical aggregation (`generate_summary_table`)
    - Mean convergence curve generation across seeds with optimal reference lines (`plot_convergence`)
    - 2D champion route mapping with depot and return leg visualization (`plot_best_tour`)
- `BA/Part_A/experiments.py`:
    - Integration of visualization routines and experiment progress logging
- AI was used for pseudocode structuring and README documentation formatting
