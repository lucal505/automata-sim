"""compare ForestNet 2 with the first ForestNet and a simple baseline, on forests never seen before

python -m ml2.evaluate
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ml import config as config1
from ml.dataset import FIRE, TREE, ForestDataset, encode_grid, encode_n, load_data, load_forest_fire
from ml.evaluate import BASELINE_COLOR, NET_COLOR, STATE_COLORS, TEXT_COLOR, new_figure, plt
from ml.model import load_model as load_model1
from ml.predict import simulate_exact
from ml2 import config
from ml2.dataset import generate, load_split, real_counts, simulate_burn_steps
from ml2.model import burn_histogram, count_parameters, counts_at, load_model

NEW_SIZES = {(25, 25): 300, (35, 60): 300, (80, 80): 200, (120, 120): 150, (150, 150): 100}
NEW_SEED = 777            # forests of the sizes above are not in the dataset
HARD_SIZES = {(20, 20): 300, (50, 50): 150, (100, 100): 80, (150, 150): 40, (200, 200): 40}
N_PER_SIM = 3
METHODS = ("linear", "ForestNet 1", "ForestNet 2")
COLORS = dict(zip(METHODS, ("#c9c9c9", BASELINE_COLOR, NET_COLOR)))
STATES = config1.STATE_NAMES


# ---------- questions (one forest + one N) and answers, as fractions of the grid ----------

def linear_inputs(grid, n):
    return [(grid == TREE).mean(), (grid == FIRE).mean(), n, np.sqrt(grid.size), 1]


def fit_linear(train_split):
    """baseline: fraction = a*trees + b*fires + c*N + d*side + e, fitted on the training forests"""
    rng = np.random.default_rng(config.SEED)
    inputs, targets = [], []
    for grids, burn_steps in train_split.values():
        for g, b in zip(grids[:2000], burn_steps[:2000]):
            n = random_n(rng, b)
            inputs.append(linear_inputs(g, n))
            targets.append(real_counts(g, b, n) / g.size)
    return np.linalg.lstsq(np.array(inputs), np.array(targets), rcond=None)[0]


def ask_linear(weights, grid, n):
    p = np.clip(np.array(linear_inputs(grid, n)) @ weights, 0, 1)
    return p / p.sum()


def ask_net1(model, grid, n):
    with torch.no_grad():
        n = min(n, config1.N_MAX)
        return model(encode_grid(grid)[None], encode_n(n)[None])[0].numpy()


def histograms(model, grids):
    """ForestNet 2 looks at each forest once; a few at a time to save memory"""
    return np.concatenate([burn_histogram(model, grids[i:i + 8]) for i in range(0, len(grids), 8)])


def random_n(rng, burn_steps):
    """about half of the questions are asked while the fire burns, half after it is out"""
    return int(rng.integers(0, 2 * max(int(burn_steps.max()), 1) + 1))


def ask_all(models, grids, burn_steps, seed):
    """ask every method the same questions: one row per question"""
    rng = np.random.default_rng(seed)
    hist = histograms(models["ForestNet 2"], grids)
    rows = {"real": [], "fires": [], "trees": [], "burning": [], **{m: [] for m in METHODS}}
    for g, b, h in zip(grids, burn_steps, hist):
        for _ in range(N_PER_SIM):
            n = random_n(rng, b)
            rows["real"].append(real_counts(g, b, n) / g.size)
            rows["fires"].append((g == FIRE).sum())
            rows["trees"].append((g == TREE).mean())
            rows["burning"].append(n <= b.max())
            rows["linear"].append(ask_linear(models["linear"], g, n))
            rows["ForestNet 1"].append(ask_net1(models["ForestNet 1"], g, n))
            rows["ForestNet 2"].append(counts_at(h, g, n) / g.size)
    return {name: np.array(values, dtype=float) for name, values in rows.items()}


# ---------- metrics ----------

def score(predicted, real):
    """per state: mean error in % of the cells, and R2"""
    result = {}
    for s, name in enumerate(STATES):
        ss_res = ((predicted[:, s] - real[:, s]) ** 2).sum()
        ss_tot = ((real[:, s] - real[:, s].mean()) ** 2).sum()
        result[name] = {"error_percent": float(100 * np.abs(predicted[:, s] - real[:, s]).mean()),
                        "r2": float(1 - ss_res / ss_tot)}
    return result


def scores(rows, keep=None):
    """the scores of every method, on all questions or only on some (keep)"""
    keep = np.ones(len(rows["real"]), dtype=bool) if keep is None else keep
    result = {m: score(rows[m][keep], rows["real"][keep]) for m in METHODS}
    burning = keep & (rows["burning"] == 1)
    for m in METHODS:
        result[m]["FIRE_burning"] = score(rows[m][burning], rows["real"][burning])["FIRE"]
    return {"questions": int(keep.sum()), **result}


def print_table(title, groups):
    """one row per group, TREE error in % of the cells (and R2) for every method"""
    print(f"\n{title}: TREE error in % of cells (R2)\n| | questions | " + " | ".join(METHODS) + " |")
    print("|---" * (len(METHODS) + 2) + "|")
    for name, s in groups.items():
        cells = " | ".join(f"{s[m]['TREE']['error_percent']:.2f} ({s[m]['TREE']['r2']:.3f})"
                           for m in METHODS)
        print(f"| {name} | {s['questions']} | {cells} |", flush=True)


def old_test(models):
    """the test questions of the first ForestNet: 20x20, 1-3 fires, N up to 100"""
    data = load_data()
    questions = ForestDataset(data, "test")
    n_cells = data["grids"][0].size
    hist = dict(zip(data["test_idx"], histograms(models["ForestNet 2"], data["grids"][data["test_idx"]])))
    rows = {"real": [], "burning": [], **{m: [] for m in METHODS}}
    for sim, n in zip(questions.sims, questions.ns):
        grid = data["grids"][sim]
        rows["real"].append(data["counts"][sim, n] / n_cells)
        rows["burning"].append(n < data["stable_step"][sim])
        rows["linear"].append(ask_linear(models["linear"], grid, n))
        rows["ForestNet 1"].append(ask_net1(models["ForestNet 1"], grid, n))
        rows["ForestNet 2"].append(counts_at(hist[sim], grid, n) / n_cells)
    return scores({name: np.array(values, dtype=float) for name, values in rows.items()})


def hard_forests(size, n_sims):
    """the most difficult plain forests: a single fire and 55-65% trees"""
    automaton = load_forest_fire()
    rng = np.random.default_rng([NEW_SEED, *size])
    grids, burn_steps = [], []
    for _ in range(n_sims):
        grid = np.where(rng.random(size) < rng.uniform(0.55, 0.65), TREE, 0).astype(np.int8)
        grid.flat[rng.choice(np.flatnonzero(grid == TREE))] = FIRE
        grids.append(grid)
        burn_steps.append(simulate_burn_steps(grid, automaton))
    return np.array(grids), np.array(burn_steps)


def speed(model):
    """milliseconds for one guess and for simulating until the fire is out (median of 20 forests)"""
    automaton = load_forest_fire()
    result = {}
    for size in ((20, 20), (50, 50), (100, 100), (150, 150)):
        grids, _ = generate(size, 20, NEW_SEED + 1)
        times = {"network_ms": [], "simulation_ms": []}
        for g in grids:
            start = time.perf_counter()
            counts_at(burn_histogram(model, g[None])[0], g, 50)
            middle = time.perf_counter()
            simulate_exact(g, automaton, 10**9)   # stops when nothing changes
            times["network_ms"].append(1000 * (middle - start))
            times["simulation_ms"].append(1000 * (time.perf_counter() - middle))
        result[f"{size[0]}x{size[1]}"] = {k: float(np.median(v)) for k, v in times.items()}
    return result


# ---------- plots ----------

def save_figure(fig, name):
    path = Path(config.RESULTS_DIR) / "plots" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


def plot_bars(groups, title, name):
    """TREE error of both networks for each group"""
    fig, (ax,) = new_figure(1, 9, 4.6)
    x = np.arange(len(groups))
    for k, method in enumerate(METHODS[1:]):
        values = [s[method]["TREE"]["error_percent"] for s in groups.values()]
        bars = ax.bar(x + (k - 0.5) * 0.4, values, width=0.37, color=COLORS[method], label=method)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, color=TEXT_COLOR, padding=2)
    ax.grid(axis="x", visible=False)
    ax.set_xticks(x, groups.keys())
    ax.set(ylabel="mean TREE error (% of cells)")
    fig.suptitle(title)
    fig.legend(loc="outside lower center", ncols=2, frameon=False)
    save_figure(fig, name)


def plot_pred_vs_real(rows):
    fig, axes = new_figure(3, 13, 5.2)
    for s, (ax, name) in enumerate(zip(axes, STATES)):
        real, predicted = 100 * rows["real"][:, s], 100 * rows["ForestNet 2"][:, s]
        limit = max(real.max(), predicted.max()) * 1.03
        ax.scatter(real, predicted, s=8, alpha=0.2, color=STATE_COLORS[name], linewidths=0)
        ax.plot([0, limit], [0, limit], color=TEXT_COLOR, linewidth=1)
        ax.set(title=name, xlabel="real (% of cells)", xlim=(0, limit), ylim=(0, limit))
        ax.set_box_aspect(1)
    axes[0].set_ylabel("predicted (% of cells)")
    fig.suptitle("ForestNet 2: predicted vs real (test forests, all sizes)")
    save_figure(fig, "pred_vs_real.png")


def plot_error_vs_density(rows):
    edges = np.linspace(0, 1, 11)
    group = np.clip(np.digitize(rows["trees"], edges) - 1, 0, 9)
    fig, axes = new_figure(2, 11, 4.6)
    for ax, method in zip(axes, METHODS[1:]):   # two plots, because the scales are very different
        error = 100 * np.abs(rows[method] - rows["real"])[:, TREE]
        means = [error[group == g].mean() if (group == g).sum() >= 20 else np.nan for g in range(10)]
        ax.plot(edges[:-1] + 0.05, means, marker="o", linewidth=2, markersize=6, color=COLORS[method])
        ax.axvline(0.59, color=TEXT_COLOR, linewidth=1, linestyle=":")
        ax.set(title=f"{method} (max {np.nanmax(means):.2f}%)", ylim=(0, None),
               xlabel="initial fraction of TREE cells")
    axes[0].set_ylabel("mean TREE error (% of cells)")
    fig.suptitle("TREE error by initial density (test forests, all sizes; different scales)\n"
                 "dotted line: percolation threshold ≈ 0.59")
    save_figure(fig, "error_vs_density.png")


def plot_counts_over_time(model, test_split):
    """real (full) and predicted (dashed) counts for forests of three sizes"""
    fig, axes = new_figure(3, 13, 4.6)
    for ax, size in zip(axes, ((20, 20), (50, 50), (100, 100))):
        grids, burn_steps = test_split[size]
        lasts = burn_steps.max(axis=(1, 2))
        i = np.abs(lasts - np.quantile(lasts, 0.8)).argmin()   # a fire that lasts rather long
        grid, burn = grids[i], burn_steps[i]
        h = burn_histogram(model, grid[None])[0]
        steps = np.arange(int(1.3 * lasts[i]) + 2)
        real = np.array([real_counts(grid, burn, n) for n in steps])
        predicted = np.array([counts_at(h, grid, n) for n in steps])
        for s, name in enumerate(STATES):
            ax.plot(steps, real[:, s], color=STATE_COLORS[name], linewidth=2, label=f"{name} real")
            ax.plot(steps, predicted[:, s], color=STATE_COLORS[name], linewidth=2, linestyle="--",
                    label=f"{name} predicted")
        ax.set(title=f"{size[0]}x{size[1]}, {(grid == TREE).mean():.0%} trees, "
                     f"{(grid == FIRE).sum()} fire(s)", xlabel="N (step)", ylim=(0, grid.size * 1.03))
    axes[0].set_ylabel("cells")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=6, frameon=False)
    save_figure(fig, "counts_over_time.png")


def plot_training_curves():
    path = Path(config.RESULTS_DIR) / "history.json"
    history = json.loads(path.read_text(encoding="utf-8"))["epochs"]
    epochs = [h["epoch"] for h in history]
    fig, (ax,) = new_figure(1, 7.5, 4.6)
    ax.plot(epochs, [h["train_loss"] for h in history], linewidth=2, color=BASELINE_COLOR, label="train")
    ax.plot(epochs, [h["val_loss"] for h in history], linewidth=2, color=NET_COLOR, label="validation")
    ax.set(title="ForestNet 2 training", xlabel="epoch", ylabel="loss (cross-entropy)", ylim=(0, None))
    ax.legend(frameon=False)
    save_figure(fig, "training_curves.png")


# ---------- main ----------

def main():
    argparse.ArgumentParser(description="test ForestNet 2 (no options)").parse_args()   # for -h
    model = load_model()
    models = {"linear": fit_linear(load_split("train")), "ForestNet 1": load_model1(),
              "ForestNet 2": model}
    test_split = load_split("test")

    parts = {size: ask_all(models, *data, seed=config.SEED) for size, data in test_split.items()}
    every = {k: np.concatenate([p[k] for p in parts.values()]) for k in next(iter(parts.values()))}
    by_size = {f"{s[0]}x{s[1]}": scores(p) for s, p in parts.items()}
    f20 = parts[(20, 20)]
    by_fires = {name: scores(f20, (f20["fires"] >= low) & (f20["fires"] <= high)) for name, low, high in
                (("1-3", 1, 3), ("4-15", 4, 15), ("16-40", 16, 40), ("41-120", 41, 120))}
    new_sizes = {}
    for size, n_sims in NEW_SIZES.items():
        new_sizes[f"{size[0]}x{size[1]}"] = scores(
            ask_all(models, *generate(size, n_sims, NEW_SEED), seed=NEW_SEED))

    hard = {f"{size[0]}x{size[1]}": scores(ask_all(models, *hard_forests(size, n_sims), seed=NEW_SEED))
            for size, n_sims in HARD_SIZES.items()}

    metrics = {"parameters": count_parameters(model), "all_test_forests": scores(every),
               "first_version_test": old_test(models), "by_size": by_size,
               "by_fires_20x20": by_fires, "sizes_never_trained_on": new_sizes,
               "hard_forests": hard, "speed": speed(model)}
    Path(config.RESULTS_DIR).mkdir(parents=True, exist_ok=True)
    path = Path(config.RESULTS_DIR) / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print_table("all test forests", {"all": metrics["all_test_forests"]})
    print_table("test of the first version (20x20, 1-3 fires)", {"all": metrics["first_version_test"]})
    print_table("by size", by_size)
    print_table("20x20, by number of fires", by_fires)
    print_table("sizes never trained on", new_sizes)
    print_table("hard forests (1 fire, 55-65% trees)", hard)
    print("\nspeed", json.dumps(metrics["speed"], indent=2), f"\nsaved {path}")

    plot_bars(by_size, "TREE error by forest size (test forests)", "error_by_size.png")
    plot_bars(by_fires, "TREE error by number of fires (20x20 test forests)", "error_by_fires.png")
    plot_bars(new_sizes, "TREE error on sizes never trained on", "error_new_sizes.png")
    plot_bars(hard, "TREE error on hard forests (1 fire, 55-65% trees)", "error_hard_forests.png")
    plot_pred_vs_real(every)
    plot_error_vs_density(every)
    plot_counts_over_time(model, test_split)
    plot_training_curves()


if __name__ == "__main__":
    main()
