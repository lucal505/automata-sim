"""compare ForestNet with two simple baselines and draw the plots

python -m ml.evaluate                (test split: writes results/ml/metrics.json and the plots)
python -m ml.evaluate --split val    (only prints the metrics, for choosing a model)
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from ml import config
from ml.dataset import FIRE, TREE, ForestDataset, check_data, generate, load_data
from ml.model import count_parameters, load_model

BIG_GRID = (30, 30)     # bonus: grid size never seen in training
BIG_SIMS = 500
BIG_FIRST_SEED = 1_000_000

STATE_COLORS = {"EMPTY": "#257de0", "TREE": "#00b894", "FIRE": "#f47230"}
NET_COLOR, BASELINE_COLOR = "#6a4ce2", "#8a8a8a"
TEXT_COLOR, GRID_COLOR = "#444444", "#e6e6e6"


# ---------- instances and predictions (all as fractions of the grid) ----------

def instance_table(data, split_name):
    """arrays describing every instance of a split, one row per instance"""
    dataset = ForestDataset(data, split_name)
    sims, ns = dataset.sims, dataset.ns
    grids = data["grids"]
    n_cells = grids[0].size
    return {
        "dataset": dataset,
        "n_cells": n_cells,
        "density": (grids[sims] == TREE).mean(axis=(1, 2)),  # initial fraction of trees
        "n": ns,
        "target": data["counts"][sims, ns] / n_cells,
        "active": ns < data["stable_step"][sims],            # is the fire still burning at N?
    }


def predict_mean(train, test):
    """baseline (a): always the mean of the training targets"""
    return np.tile(train["target"].mean(axis=0), (len(test["n"]), 1))


def linear_inputs(table):
    """columns: density, N, 1"""
    return np.column_stack([table["density"], table["n"], np.ones(len(table["n"]))])


def predict_linear(train, test):
    """baseline (b): a * density + b * N + c for each state, fitted on the training split"""
    weights, *_ = np.linalg.lstsq(linear_inputs(train), train["target"], rcond=None)
    prediction = np.clip(linear_inputs(test) @ weights, 0, 1)
    return prediction / prediction.sum(axis=1, keepdims=True)


def predict_net(model, table):
    """ForestNet's predictions"""
    with torch.no_grad():
        batches = [model(grid, n) for grid, n, _ in DataLoader(table["dataset"], 256)]
    return torch.cat(batches).numpy().astype(float)


# ---------- metrics ----------

def mae_r2(prediction, target, n_cells):
    """mean absolute error (in cells) and R2 for one state"""
    ss_res = ((target - prediction) ** 2).sum()                                 #actual error
    ss_tot = ((target - target.mean()) ** 2).sum()                              #error of always guessing the average
    return {"mae": float(np.abs(target - prediction).mean() * n_cells),
            "r2": float(1 - ss_res / ss_tot)}


def method_metrics(prediction, table):
    """metrics of one method: every state, all states together, FIRE while it still burns"""
    target, n_cells, active = table["target"], table["n_cells"], table["active"]
    metrics = {name: mae_r2(prediction[:, s], target[:, s], n_cells)
               for s, name in enumerate(config.STATE_NAMES)}
    metrics["overall_mae"] = float(np.abs(target - prediction).mean() * n_cells)
    metrics["FIRE_active_only"] = mae_r2(prediction[active, FIRE], target[active, FIRE], n_cells)
    return metrics


def print_metrics(title, metrics):
    """print a Markdown table: one row per method, MAE (cells) / R2"""
    columns = [*config.STATE_NAMES, "FIRE_active_only"]
    print(f"\n{title}\n| Method | " + " | ".join(columns) + " | overall MAE |")
    print("|---" * (len(columns) + 2) + "|")
    for method, m in metrics.items():
        cells = " | ".join(f"{m[c]['mae']:.2f} / {m[c]['r2']:.3f}" for c in columns)
        print(f"| {method} | {cells} | {m['overall_mae']:.2f} |")


# ---------- plots ----------

def new_figure(n_plots, width, height):
    """figure with n_plots plots side by side, in the common style"""
    fig, axes = plt.subplots(1, n_plots, figsize=(width, height), squeeze=False,
                             layout="constrained")
    for ax in axes[0]:
        ax.grid(color=GRID_COLOR, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bbbbbb")
        ax.tick_params(colors=TEXT_COLOR)
    return fig, axes[0]


def save_figure(fig, name):
    path = Path(config.PLOTS_DIR) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


def plot_pred_vs_real(prediction, table):
    """predicted vs real counts, one scatter per state; perfect predictions are on the diagonal"""
    fig, axes = new_figure(3, 13, 5.2)
    for s, (ax, name) in enumerate(zip(axes, config.STATE_NAMES)):
        real = table["target"][:, s] * table["n_cells"]
        predicted = prediction[:, s] * table["n_cells"]
        limit = max(real.max(), predicted.max()) * 1.03
        ax.scatter(real, predicted, s=8, alpha=0.2, color=STATE_COLORS[name], linewidths=0)
        ax.plot([0, limit], [0, limit], color=TEXT_COLOR, linewidth=1)
        ax.set(title=name, xlabel="real count (cells)", xlim=(0, limit), ylim=(0, limit))
        ax.set_box_aspect(1)
    axes[0].set_ylabel("predicted count (cells)")
    fig.suptitle("ForestNet: predicted vs real counts (test split)")
    save_figure(fig, "pred_vs_real.png")


def plot_error_vs_density(net, linear, table):
    """mean absolute TREE error for 10 groups of initial density"""
    density = table["density"]
    edges = np.linspace(density.min(), density.max(), 11)
    centers = (edges[:-1] + edges[1:]) / 2
    group = np.clip(np.digitize(density, edges) - 1, 0, 9)
    fig, (ax,) = new_figure(1, 7.5, 4.6)
    for prediction, label, color in ((linear, "linear baseline", BASELINE_COLOR),
                                     (net, "ForestNet", NET_COLOR)):
        error = np.abs(prediction[:, TREE] - table["target"][:, TREE]) * table["n_cells"]
        means = [error[group == g].mean() if (group == g).any() else np.nan for g in range(10)]
        ax.plot(centers, means, marker="o", linewidth=2, markersize=6, color=color, label=label)
    ax.axvline(0.59, color=TEXT_COLOR, linewidth=1, linestyle=":")
    ax.text(0.595, 0.03, "percolation threshold ≈ 0.59", transform=ax.get_xaxis_transform(),
            color=TEXT_COLOR, fontsize=9)
    ax.set(title="TREE error by initial density (test split)", ylim=(0, None),
           xlabel="initial fraction of TREE cells", ylabel="mean absolute error (cells)")
    ax.legend(frameon=False)
    save_figure(fig, "error_vs_density.png")


def plot_counts_over_time(model, data):
    """real (full) and predicted (dashed) counts for a low, a medium and a high density grid"""
    sims = data["test_idx"]
    density = (data["grids"][sims] == TREE).mean(axis=(1, 2))
    steps = np.arange(config.N_MAX + 1)
    n_cells = data["grids"][0].size
    fig, axes = new_figure(3, 13, 4.6)
    for ax, wanted, title in zip(axes, (0.4, 0.6, 0.75), ("low", "medium", "high")):
        i = np.abs(density - wanted).argmin()
        sim = sims[i]
        one = {"grids": data["grids"], "counts": data["counts"], "test_idx": np.array([sim])}
        dataset = ForestDataset(one, "test")
        dataset.sims, dataset.ns = np.full(len(steps), sim), steps  # ask every N once
        predicted = predict_net(model, {"dataset": dataset}) * n_cells
        for s, name in enumerate(config.STATE_NAMES):
            ax.plot(steps, data["counts"][sim, :, s], color=STATE_COLORS[name], linewidth=2,
                    label=f"{name} real")
            ax.plot(steps, predicted[:, s], color=STATE_COLORS[name], linewidth=2,
                    linestyle="--", label=f"{name} predicted")
        ax.set(title=f"{title} density ({density[i]:.2f})", xlabel="N (step)",
               ylim=(0, n_cells * 1.03))
    axes[0].set_ylabel("cells")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=6, frameon=False)
    save_figure(fig, "counts_over_time.png")


def plot_training_curves():
    """training and validation loss per epoch"""
    history = json.loads(Path(config.HISTORY_PATH).read_text(encoding="utf-8"))["epochs"]
    epochs = [h["epoch"] for h in history]
    fig, (ax,) = new_figure(1, 7.5, 4.6)
    ax.plot(epochs, [h["train_loss"] for h in history], linewidth=2, color=BASELINE_COLOR,
            label="train")
    ax.plot(epochs, [h["val_loss"] for h in history], linewidth=2, color=NET_COLOR,
            label="validation")
    ax.set(title="ForestNet training", xlabel="epoch", ylabel="loss (MSE of the fractions)",
           ylim=(0, None))
    ax.legend(frameon=False)
    save_figure(fig, "training_curves.png")


# ---------- main ----------

def big_grid_metrics(model):
    """bonus: the same network on larger grids"""
    print(f"\ngenerating {BIG_SIMS} simulations of {BIG_GRID[0]}x{BIG_GRID[1]}")
    data = generate(BIG_SIMS, BIG_GRID, BIG_FIRST_SEED)
    check_data(data)
    data["test_idx"] = np.arange(BIG_SIMS)
    table = instance_table(data, "test")
    metrics = method_metrics(predict_net(model, table), table)
    for name in config.STATE_NAMES:
        metrics[name]["mae_percent_of_cells"] = 100 * metrics[name]["mae"] / table["n_cells"]
    return metrics


def main():
    parser = argparse.ArgumentParser(description="evaluate ForestNet")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--model", default=config.MODEL_PATH)
    args = parser.parse_args()

    data = load_data()
    model = load_model(args.model)
    train, table = instance_table(data, "train"), instance_table(data, args.split)
    predictions = {
        "mean": predict_mean(train, table),
        "linear": predict_linear(train, table),
        "ForestNet": predict_net(model, table),
    }
    metrics = {method: method_metrics(p, table) for method, p in predictions.items()}
    print_metrics(f"{args.split} split, MAE in cells / R2", metrics)
    if args.split == "val":
        return

    big = big_grid_metrics(model)
    print_metrics("bonus: ForestNet on 30x30 grids, MAE in cells / R2", {"ForestNet": big})
    result = {"test_instances": len(table["n"]), "active_instances": int(table["active"].sum()),
              "parameters": count_parameters(model), "methods": metrics,
              "bonus_30x30": {"instances": BIG_SIMS * config.N_PER_SIM, "ForestNet": big}}
    Path(config.METRICS_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(config.METRICS_PATH).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\nsaved {config.METRICS_PATH}")

    plot_pred_vs_real(predictions["ForestNet"], table)
    plot_error_vs_density(predictions["ForestNet"], predictions["linear"], table)
    plot_counts_over_time(model, data)
    plot_training_curves()


if __name__ == "__main__":
    main()
