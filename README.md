# ACIT 4610 — Final Group Project (Group 1)

**Group 1 Members:** Alexander Hoem, Michael Huse, Noah Øfsti, Niklas Goldhan

Repository for the two problems in the ACIT 4610 Evolutionary Artificial Intelligence and Robotics Portfolio (2026):

## Repository Structure

- [`BA/`](BA/) — **Problem 1: Bees Algorithm (BA)**
  - [`BA/Part_A/`](BA/Part_A/) — Discrete Route Planning: Symmetric Travelling Salesman Problem (TSP) with Swap and Segment Reversal neighborhoods ([Part A README](BA/Part_A/README.md))
  - [`BA/PartB/`](BA/PartB/) — Continuous Function Optimization on Sphere, Rosenbrock, Rastrigin, and Ackley at `D = 10, 30` ([Part B README](BA/PartB/README.md))
- [`ES/`](ES/) — **Problem 2: Portfolio Optimization via Evolution Strategies (ES)** using `(1+1)-ES`, `(μ+λ)-ES`, and `(μ,λ)-ES` across 5 OR-Library datasets and 3 return targets ([ES README](ES/README.md))

## Environment & Dependencies

- **Python:** `>= 3.13`
- **Dependencies (pinned in [`uv.lock`](uv.lock) and [`pyproject.toml`](pyproject.toml)):**
  - `numpy==2.5.4`
  - `matplotlib==3.11.2`
  - `pandas==3.1.1` (also listed in [`BA/Part_A/requirements.txt`](BA/Part_A/requirements.txt))

### Installation with `uv` (recommended)

Run from the repository root (`ACIT4610_Final_Assingment/`):

```bash
uv sync
```

### Installation with `pip` / `venv`

```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install numpy==2.5.4 matplotlib==3.11.2 pandas==3.1.1
```

## Quick-Start Commands

> **Note:** Run Part A and ES commands from the **repository root** (`ACIT4610_Final_Assingment/`), and Part B commands from **`BA/PartB/`** (as detailed in each sub-README).

### Problem 1 — Part A: Bees Algorithm for TSP

- **Full experiment suite** (120 runs, summary table, convergence & route plots):
  ```bash
  uv run BA/Part_A/experiments.py
  ```

### Problem 1 — Part B: Bees Algorithm for Continuous Functions

Run from `BA/PartB/`:

- **Function definition check** (SFU reference points at `D = 10, 30`):
  ```bash
  uv run check_functions.py
  ```

- **Full experiment suite** (80 runs, summary CSV, convergence & boxplot figures):
  ```bash
  uv run bench.py
  ```

### Problem 2 — Portfolio Optimization via Evolution Strategies

Run from the repository root:

- **Full experiment suite** (15 cases × 3 variants × 10 seeds = 450 runs):
  ```bash
  uv run python -m ES.benchmark
  ```

## Dataset & Benchmark Sources

- **Problem 1 Part A (TSPLIB):** <https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/>
- **Problem 1 Part B (SFU Virtual Library of Simulation Experiments):** <https://www.sfu.ca/~ssurjano/>
- **Problem 2 (OR-Library Portfolio Optimization):** <https://people.brunel.ac.uk/~mastjjb/jeb/orlib/portinfo.html>

## Use of AI

AI tools were used strictly as coding, debugging, plotting, and documentation aids and not for writing the final report. AI-assisted code sections are marked in source files, and detailed disclosures are provided in each sub-README:
- [`BA/Part_A/README.md`](BA/Part_A/README.md#ai-usage-declaration)
- [`BA/PartB/README.md`](BA/PartB/README.md#use-of-ai)
- [`ES/README.md`](ES/README.md#use-of-ai)
