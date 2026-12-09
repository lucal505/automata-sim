"""
    python predict.py experiments/forest_fire_nn.json
    python predict.py experiments/forest_fire_nn.json --generations 50
    python predict.py experiments/forest_fire_nn.json --model ml      (the first network)
    python predict.py experiments/forest_fire_nn.json --no-check      (only the network's guess)
    python predict.py experiments/forest_fire_nn.json --show-grid     (print generation 0 even if big)
    python predict.py experiments/forest_fire_nn.json --hide-grid     (never print generation 0)
"""

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path


def use_venv_if_needed():
    """if this Python has no PyTorch, run the same command with the Python from .venv"""
    if importlib.util.find_spec("torch"):
        return
    venv = Path(__file__).resolve().parent / ".venv"
    for python in (venv / "bin" / "python", venv / "Scripts" / "python.exe"):  # Linux/Mac, Windows
        if python.exists() and Path(sys.prefix).resolve() != venv:
            sys.exit(subprocess.call([str(python), *sys.argv]))
    sys.exit("Error: PyTorch is not installed, run: pip install -r requirements.txt")


use_venv_if_needed()

from cellab.experiment import load_experiment
from cellab.textgrid import grid_to_text
import ml.config
import ml.predict
import ml2.config
import ml2.predict
from ml.config import STATE_NAMES
from ml.dataset import EMPTY, FIRE, load_forest_fire
from ml.predict import simulate_exact

# the networks to choose from, by folder name
NETWORKS = {"ml": ml.predict.predict_counts, "ml2": ml2.predict.predict_counts}

# generation 0 is printed only if it has at most this many rows and columns (unless --show-grid)
MAX_PRINTED_SIDE = 50


def print_grid0(grid, automaton, show, hide):
    """print generation 0, unless it is too big for the terminal or the user asked not to"""
    rows, cols = grid.shape
    if show or (not hide and max(rows, cols) <= MAX_PRINTED_SIDE):
        print(f"{automaton['name']}: generation 0")
        print(grid_to_text(grid, automaton) + "\n")
    elif hide:
        print(f"{automaton['name']}: generation 0 is {rows}x{cols}, not printed\n")
    else:
        print(f"{automaton['name']}: generation 0 is {rows}x{cols}, too big to print "
              f"(use --show-grid to print it)\n")


def warn_if_unusual(grid, model):
    """a network is only reliable on forests like the ones it was trained on"""
    rows, cols = grid.shape
    n_fires = int((grid == FIRE).sum())
    trees = (grid != EMPTY).mean()
    if model == "ml":
        low_fires, high_fires = ml.config.FIRES_RANGE
        low, high = ml.config.DENSITY_RANGE
        size = ml.config.GRID_SIZE
        usual = grid.shape == size and low_fires <= n_fires <= high_fires and low <= trees <= high
        trained_on = (f"{size[0]}x{size[1]} forests with {low_fires}-{high_fires} fires and "
                      f"{low:.0%}-{high:.0%} trees")
    else:
        side = max(max(size) for size in ml2.config.SIMS_PER_SIZE)
        fire_share, low = ml2.config.MAX_FIRE_SHARE, ml2.config.DENSITY_RANGE[0]
        usual = max(rows, cols) <= side and n_fires <= fire_share * grid.size and trees >= low
        trained_on = (f"forests up to {side}x{side}, with at most {fire_share:.0%} fires and "
                      f"at least {low:.0%} trees")
    if not usual:
        print(f"Warning: this network was trained on {trained_on}.\nThis one is {rows}x{cols}, with "
              f"{n_fires} fires and {trees:.0%} trees, so the guess can be less accurate.\n")


def print_comparison(guess, real, n, model):
    """table: the network's guess next to the simulated answer"""
    print(f"after {n} generations (network: {model})\n")
    print(f"{'':8}{'network':>10}{'real':>10}{'error':>10}")
    for name in STATE_NAMES:
        print(f"{name:8}{guess[name]:>10}{real[name]:>10}{abs(guess[name] - real[name]):>10}")


def print_guess(guess, n, model):
    """table: only the network's guess, nothing simulated"""
    print(f"after {n} generations (network: {model})\n")
    print(f"{'':8}{'network':>10}")
    for name in STATE_NAMES:
        print(f"{name:8}{guess[name]:>10}")


def main():
    parser = argparse.ArgumentParser(
        description="CelLab: guess the cell counts of a Forest Fire with the neural network.")
    parser.add_argument("experiment", help="experiment JSON file")
    parser.add_argument("--generations", type=int,
                        help="use this number instead of the one in the experiment file")
    parser.add_argument("--model", choices=NETWORKS, default="ml2",
                        help="ml = the first network, ml2 = the improved one (default)")
    parser.add_argument("--no-check", action="store_true",
                        help="only show the network's guess, without simulating the real answer")
    grid_option = parser.add_mutually_exclusive_group()
    grid_option.add_argument("--show-grid", action="store_true",
                             help=f"always print generation 0 (by default only up to "
                                  f"{MAX_PRINTED_SIDE}x{MAX_PRINTED_SIDE})")
    grid_option.add_argument("--hide-grid", action="store_true",
                             help="never print generation 0")
    args = parser.parse_args()

    try:
        experiment, automaton, grid0 = load_experiment(args.experiment)
        if automaton != load_forest_fire():
            raise ValueError("the neural network only knows the Forest Fire automaton")
        n = experiment["generations"] if args.generations is None else args.generations
        if n < 0:
            raise ValueError(f"generations must be >= 0, got {n}")
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print_grid0(grid0, automaton, args.show_grid, args.hide_grid)
    warn_if_unusual(grid0, args.model)
    guess = NETWORKS[args.model](grid0, n)
    if args.no_check:
        print_guess(guess, n, args.model)
    else:
        print_comparison(guess, simulate_exact(grid0, automaton, n), n, args.model)


if __name__ == "__main__":
    main()
