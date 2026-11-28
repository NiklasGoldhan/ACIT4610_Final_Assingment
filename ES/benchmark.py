#---AI Generated Start---
"""Run all ES variants on the 15 test cases and save the results."""

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from ES.base import PortfolioData, ESBase, BUDGET
from ES.one_plus_one import OnePlusOneES
from ES.population_es import MuPlusLambdaES, MuCommaLambdaES

ES_DIRECTORY = Path(__file__).resolve().parent
DATA_DIRECTORY = ES_DIRECTORY / "data"
RESULTS_DIRECTORY = ES_DIRECTORY / "results"
PLOTS_DIRECTORY = ES_DIRECTORY / "plots"

DATASETS = ["port1", "port2", "port3", "port4", "port5"]
SEEDS = list(range(10))
CONVERGENCE_CASE = "port5_alpha050"
VARIANTS = {
    "(1+1)-ES": OnePlusOneES,
    "(mu+lambda)-ES": MuPlusLambdaES,
    "(mu,lambda)-ES": MuCommaLambdaES,
}


def fmt(value, style):
    return format(value, style) if np.isfinite(value) else "N/A"


def write_csv(rows, path):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def parser_validation_port1(problem, Req, targets):
    """Check port1 against the assignment checkpoint values."""
    u = np.full(problem.mean_return.size, 1 / problem.mean_return.size)
    assert np.isclose(Req, 0.003504064516129), "equal return is wrong"
    assert np.isclose(u @ problem.cov @ u, 0.001130937943724), "equal variance is wrong"
    assert np.isclose(targets[0.50], 0.007184532258065), "alpha 0.50 target is wrong"
    print("port1 validation passed")


def load_test_cases():
    """Return the 15 test cases as (case_name, problem, Rmin)."""
    cases = []
    for dataset in DATASETS:
        problem = PortfolioData.load_data(DATA_DIRECTORY / f"{dataset}.txt")
        Req, targets = ESBase.target_calculations(problem.mean_return)
        if dataset == "port1":
            parser_validation_port1(problem, Req, targets)
        for alpha, Rmin in targets.items():
            cases.append((f"{dataset}_alpha{round(alpha * 100):03d}", problem, Rmin))
    return cases


def run_all_experiments(test_cases):
    """Run all trials; keep histories only for the required convergence plot."""
    rows = []
    keep_histories = any(case[0] == CONVERGENCE_CASE for case in test_cases)
    histories = {name: [] for name in VARIANTS} if keep_histories else None
    total = len(test_cases) * len(VARIANTS) * len(SEEDS)
    done = 0

    for case_name, problem, Rmin in test_cases:
        for variant_name, cls in VARIANTS.items():
            for seed in SEEDS:
                done += 1
                es = cls(problem, Rmin, seed=seed)
                result = es.run()
                row = {
                    "case_name": case_name,
                    "variant": variant_name,
                    "seed": seed,
                    "assets": es.n,
                    "Rmin": Rmin,
                    "valid": es.is_feasible(result.weights),
                    "variance": result.variance,
                    "expected_return": result.expected_return,
                    "evaluations": result.num_evaluations,
                    "runtime": result.runtime,
                    "weights": " ".join(f"{w:.10g}" for w in result.weights),
                }
                rows.append(row)
                if histories is not None and case_name == CONVERGENCE_CASE:
                    histories[variant_name].append(result.history)
                print(
                    f"[{done}/{total}] {case_name} | {variant_name} | seed {seed} | "
                    f"variance {row['variance']:.4e} | valid {row['valid']} | "
                    f"{row['runtime']:.2f} s"
                )
    return rows, histories


def summarize(rows):
    """One row per case and variant. Variance stats use valid runs only."""
    groups = {}
    for row in rows:
        groups.setdefault((row["case_name"], row["variant"]), []).append(row)

    summary = []
    for (case_name, variant), runs in groups.items():
        vars_ = [r["variance"] for r in runs if r["valid"] and np.isfinite(r["variance"])]
        summary.append({
            "case_name": case_name,
            "variant": variant,
            "assets": runs[0]["assets"],
            "Rmin": runs[0]["Rmin"],
            "best_variance": np.min(vars_) if vars_ else np.nan,
            "mean_variance": np.mean(vars_) if vars_ else np.nan,
            "std_variance": np.std(vars_, ddof=1) if len(vars_) > 1 else np.nan,
            "valid_runs": f"{len(vars_)}/{len(runs)}",
            "mean_runtime": np.mean([r["runtime"] for r in runs]),
        })
    return summary


def load_summary(path):
    """Read summary.csv so plots can be rebuilt without rerunning."""
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        row["assets"] = int(row["assets"])
        for key in ("Rmin", "best_variance", "mean_variance", "std_variance", "mean_runtime"):
            row[key] = float(row[key])
    return rows


def relative_to_best(matrix):
    """Percent above the best finite value in each row."""
    out = np.full_like(matrix, np.nan)
    for i, values in enumerate(matrix):
        ok = np.isfinite(values)
        if not np.any(ok):
            continue
        lowest = np.min(values[ok])
        if lowest > 0:
            out[i, ok] = 100 * (values[ok] / lowest - 1)
        elif lowest == 0:
            out[i, ok & (values == 0)] = 0
    return out


def save_summary_table(summary, suffix=""):
    """Save the assignment summary table as a figure."""
    lookup = {(r["case_name"], r["variant"]): r for r in summary}
    cases = sorted({r["case_name"] for r in summary})
    headers = [
        "Case", "Assets", "R_min", "Variant", "Best variance",
        "Mean variance", "Std", "Feasible", "Mean runtime (s)",
    ]
    table_rows, lowest_mean, case_groups = [], [], []

    for case_i, case in enumerate(cases):
        rows = [lookup[case, name] for name in VARIANTS if (case, name) in lookup]
        best_mean = min(
            (r["mean_variance"] for r in rows if np.isfinite(r["mean_variance"])),
            default=np.nan,
        )
        for i, row in enumerate(rows):
            first = i == 0
            table_rows.append([
                case if first else "",
                str(row["assets"]) if first else "",
                fmt(row["Rmin"], ".6f") if first else "",
                row["variant"],
                fmt(row["best_variance"], ".4e"),
                fmt(row["mean_variance"], ".4e"),
                fmt(row["std_variance"], ".2e"),
                row["valid_runs"],
                fmt(row["mean_runtime"], ".2f"),
            ])
            lowest_mean.append(row["mean_variance"] == best_mean)
            case_groups.append(case_i)

    fig, ax = plt.subplots(figsize=(13, 0.3 * (len(table_rows) + 1) + 1.2))
    ax.axis("off")
    table = ax.table(
        cellText=table_rows, colLabels=headers, cellLoc="center",
        colWidths=[0.15, 0.07, 0.10, 0.16, 0.13, 0.13, 0.10, 0.08, 0.12],
        bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for col in range(len(headers)):
        table[0, col].set_facecolor("#e4e9ef")
        table[0, col].get_text().set_weight("bold")

    mean_col = headers.index("Mean variance")
    for row_i, (group, is_best) in enumerate(zip(case_groups, lowest_mean), start=1):
        if group % 2:
            for col in range(len(headers)):
                table[row_i, col].set_facecolor("#f4f6f8")
        if is_best:
            table[row_i, mean_col].set_facecolor("#d7efda")
            table[row_i, mean_col].get_text().set_weight("bold")

    ax.set_title(f"Summary of results per case and variant ({len(SEEDS)} runs each)", pad=12)
    fig.text(
        0.5, 0.01,
        "Returns and variances are weekly decimal values. Variance statistics use feasible runs only; "
        "Std is the sample standard deviation (n − 1).\n"
        "Green: lowest mean variance in the case, compared at full precision; displayed values are rounded. "
        "Mean runtime is averaged over all runs.",
        ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.99))
    path = PLOTS_DIRECTORY / f"summary_table{suffix}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


def save_comparison_heatmaps(summary, suffix=""):
    """Plot best/mean variance % above the best tested value in each case."""
    cases = sorted({r["case_name"] for r in summary})
    lookup = {(r["case_name"], r["variant"]): r for r in summary}
    diffs = [
        relative_to_best(np.array([
            [lookup.get((case, name), {}).get(metric, np.nan) for name in VARIANTS]
            for case in cases
        ], dtype=float))
        for metric in ("best_variance", "mean_variance")
    ]

    write_csv([
        {
            "case_name": case,
            "variant": name,
            "best_difference_percent": diffs[0][i, j],
            "mean_difference_percent": diffs[1][i, j],
        }
        for i, case in enumerate(cases)
        for j, name in enumerate(VARIANTS)
    ], RESULTS_DIRECTORY / f"comparison_heatmaps{suffix}.csv")

    finite = np.concatenate([d[np.isfinite(d)] for d in diffs])
    vmax = max(1.0, float(np.max(finite))) if finite.size else 1.0
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("lightgray")

    fig, axes = plt.subplots(
        1, 2, sharey=True,
        figsize=(13, max(4.5, 0.42 * len(cases) + 2.5)),
        layout="constrained",
    )
    for ax, matrix, title in zip(
        axes, diffs, ("Best variance across seeds", "Mean variance across seeds")
    ):
        plot = ax.imshow(np.ma.masked_invalid(matrix), aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
        ax.set_title(title)
        ax.set_xticks(range(len(VARIANTS)), list(VARIANTS), rotation=12)
        ax.set_yticks(range(len(cases)), cases)
        ax.set_xlabel("ES variant")
        for i in range(len(cases)):
            for j in range(len(VARIANTS)):
                value = matrix[i, j]
                label = f"{value:.2f}%" if np.isfinite(value) else "N/A"
                if 0 < value < 0.005:
                    label = "<0.01%"
                ax.text(
                    j, i, label, ha="center", va="center", fontsize=9,
                    color="white" if np.isfinite(value) and value > vmax / 2 else "black",
                )

    axes[0].set_ylabel("Dataset and return target")
    fig.colorbar(plot, ax=axes, label="Difference from best tested value in that case (%)", shrink=0.85)
    fig.suptitle("Solution quality: strongest result and typical performance")
    fig.supxlabel(
        "100 × (variant value / lowest case value − 1), calculated separately for each panel.\n"
        "Valid, finite runs only. 0% is the best tested value among the three variants.\n"
        "N/A: unavailable result or undefined percentage for a zero baseline.",
        fontsize=9,
    )
    path = PLOTS_DIRECTORY / f"comparison_heatmaps{suffix}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


def save_convergence(histories, case_name):
    """Save best-so-far logs and plot the mean per variant."""
    log_path = RESULTS_DIRECTORY / f"convergence_{case_name}.npz"
    np.savez_compressed(log_path, **histories)
    print(f"Saved {log_path}")

    plt.figure(figsize=(8, 5))
    for name, runs in histories.items():
        mean_history = np.mean(runs, axis=0)
        plt.plot(np.arange(1, len(mean_history) + 1), mean_history, label=name)
    plt.yscale("log")
    plt.title(f"Convergence on {case_name} (mean of {len(SEEDS)} runs)")
    plt.xlabel("Objective evaluations")
    plt.ylabel("Mean best-so-far portfolio variance (log scale)")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plot_path = PLOTS_DIRECTORY / f"convergence_{case_name}.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"Saved {plot_path}")


def print_summary(summary):
    print(f"\n{'case':<16} {'variant':<16} {'best':>12} {'mean':>12} "
          f"{'std':>12} {'valid':>6} {'time':>7}")
    for row in summary:
        print(
            f"{row['case_name']:<16} {row['variant']:<16} "
            f"{row['best_variance']:>12.4e} {row['mean_variance']:>12.4e} "
            f"{row['std_variance']:>12.4e} {row['valid_runs']:>6} "
            f"{row['mean_runtime']:>6.2f}s"
        )


def main():
    parser = argparse.ArgumentParser(description="Benchmark the ES variants.")
    parser.add_argument("--case", help="run a single test case, e.g. port1_alpha050")
    parser.add_argument(
        "--tables-only", action="store_true",
        help="rebuild summary table and heatmaps from summary.csv without rerunning",
    )
    args = parser.parse_args()
    RESULTS_DIRECTORY.mkdir(exist_ok=True)
    PLOTS_DIRECTORY.mkdir(exist_ok=True)
    suffix = f"_{args.case}" if args.case else ""

    if args.tables_only:
        summary = load_summary(RESULTS_DIRECTORY / f"summary{suffix}.csv")
        save_summary_table(summary, suffix)
        save_comparison_heatmaps(summary, suffix)
        return

    test_cases = load_test_cases()
    if args.case:
        test_cases = [case for case in test_cases if case[0] == args.case]
    if not test_cases:
        raise ValueError(f"Unknown test case {args.case}")

    print(
        f"{len(test_cases)} test case(s), {len(VARIANTS)} variants, "
        f"{len(SEEDS)} seeds, {BUDGET} evaluations per run\n"
    )
    rows, histories = run_all_experiments(test_cases)
    summary = summarize(rows)
    write_csv(rows, RESULTS_DIRECTORY / f"raw_runs{suffix}.csv")
    write_csv(summary, RESULTS_DIRECTORY / f"summary{suffix}.csv")
    save_summary_table(summary, suffix)
    save_comparison_heatmaps(summary, suffix)
    if histories is not None:
        save_convergence(histories, CONVERGENCE_CASE)
    print_summary(summary)


if __name__ == "__main__":
    main()

#---AI Generated End---
