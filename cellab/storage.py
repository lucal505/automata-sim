"""Store and recover runs: save_run(), load_run(), resume_run()."""

import json
import re
from pathlib import Path

import numpy as np

from cellab.engine import is_int, load_automaton, read_json
from cellab.experiment import run_generations

RUN_FIELDS = {"automaton_name", "automaton_path", "experiment", "generations"}


def save_run(path, automaton, experiment, generations):
    """Write a run file: automaton name/path, the experiment, and the stored generations."""
    run = {
        "automaton_name": automaton["name"],
        "automaton_path": experiment["automaton"],
        "experiment": experiment,
        "generations": [{"generation": g["generation"], "grid": np.asarray(g["grid"]).tolist()}
                        for g in generations],
    }
    text = json.dumps(run, indent=2)
    # Readability: put each list of numbers (one grid row) on a single line.
    text = re.sub(r"\[\s*(-?\d+(?:,\s*-?\d+)*)\s*\]",
                  lambda m: "[" + re.sub(r",\s*", ", ", m.group(1)) + "]", text)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def load_run(path):
    """Read a run file; the grids are returned as NumPy arrays."""
    run = read_json(path)
    if not isinstance(run, dict) or set(run) != RUN_FIELDS:
        raise ValueError(f"{path}: not a run file (expected fields: {', '.join(sorted(RUN_FIELDS))})")
    if not run["generations"]:
        raise ValueError(f"{path}: run file has no generations")
    for g in run["generations"]:
        g["grid"] = np.array(g["grid"], dtype=int)
    return run


def resume_run(path, extra_generations):
    """Continue a saved run from its last stored generation and save it again.

    Gives the same result as one uninterrupted run (e.g. 10 + 5 == 15).
    """
    if not is_int(extra_generations) or extra_generations < 0:
        raise ValueError(f"extra generations must be an integer >= 0, got {extra_generations!r}")

    run = load_run(path)
    automaton = load_automaton(run["automaton_path"])
    experiment = run["experiment"]
    store_intermediate = experiment["store_intermediate"]
    generations = run["generations"]
    last = generations[-1]

    new = run_generations(last["grid"], automaton, last["generation"],
                          extra_generations, store_intermediate)
    if not store_intermediate and new and len(generations) > 1:
        generations = generations[:-1]  # keep only generation 0 and the new last one

    experiment["generations"] = last["generation"] + extra_generations
    run["generations"] = generations + new
    save_run(path, automaton, experiment, run["generations"])
    return run
