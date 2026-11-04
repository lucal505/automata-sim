"""One concrete run of an automaton: load + validate experiment JSON,
build the initial grid, and simulate N generations with engine.step()."""

import numpy as np

from cellab.engine import check_fields, is_int, load_automaton, read_json, step
from cellab.textgrid import text_to_rows

EXPERIMENT_FIELDS = {"automaton", "size", "initial_state", "generations",
                     "store_intermediate", "output"}
INITIAL_MODES = {"manual": {"grid"}, "random": {"seed", "probabilities"}}


def validate_experiment(data, where="experiment"):
    """Check the experiment's fields and types. Raise ValueError on the first problem.

    The contents of the initial state (symbols, states, size) are checked in
    initial_grid(), because that needs the automaton.
    """
    check_fields(data, EXPERIMENT_FIELDS, EXPERIMENT_FIELDS, where)

    if not isinstance(data["automaton"], str) or not data["automaton"]:
        raise ValueError(f"{where}: automaton must be a path to an automaton JSON file")

    size = data["size"]
    if (not isinstance(size, list) or len(size) != 2
            or not all(is_int(n) and n >= 1 for n in size)):
        raise ValueError(f"{where}: size must be [rows, cols], both integers >= 1, got {size!r}")

    generations = data["generations"]
    if not is_int(generations) or generations < 0:
        raise ValueError(f"{where}: generations must be an integer >= 0, got {generations!r}")

    if not isinstance(data["store_intermediate"], bool):
        raise ValueError(f"{where}: store_intermediate must be true or false")

    output = data["output"]
    if not isinstance(output, str) or not output.endswith(".json") or output == ".json":
        raise ValueError(f"{where}: output must be a file path ending in .json, got {output!r}")

    init = data["initial_state"]
    init_where = f"{where}: initial_state"
    if not isinstance(init, dict) or "mode" not in init:
        raise ValueError(f"{init_where}: must be an object with a 'mode' field")
    if init["mode"] not in INITIAL_MODES:
        raise ValueError(f"{init_where}: mode {init['mode']!r} is not allowed "
                         f"(allowed: {', '.join(repr(m) for m in INITIAL_MODES)})")
    fields = {"mode", *INITIAL_MODES[init["mode"]]}
    check_fields(init, fields, fields, f"{init_where} ({init['mode']})")


def load_experiment(path):
    """Read and validate an experiment file and its automaton.

    Returns (experiment, automaton, grid0). Building grid0 here means every
    problem in the file is reported before anything is simulated.
    """
    experiment = read_json(path)
    validate_experiment(experiment, where=str(path))
    automaton = load_automaton(experiment["automaton"])
    grid0 = initial_grid(experiment, automaton, where=f"{path}: initial_state")
    return experiment, automaton, grid0


def initial_grid(experiment, automaton, where="initial_state"):
    """Build generation 0 (manual or random). Raise ValueError if it does not fit the automaton."""
    init = experiment["initial_state"]
    rows, cols = experiment["size"]
    if init["mode"] == "manual":
        return manual_grid(init["grid"], automaton, rows, cols, where)
    return random_grid(init["seed"], init["probabilities"], automaton, rows, cols, where)


def manual_grid(lines, automaton, rows, cols, where):
    """Grid written by hand: a list of symbol strings, or a list of lists of ints."""
    if not isinstance(lines, list) or not lines:
        raise ValueError(f"{where}.grid: must be a non-empty list")

    if all(isinstance(line, str) for line in lines):
        try:
            cells = text_to_rows(lines, automaton)
        except ValueError as e:
            raise ValueError(f"{where}.grid: {e}")
    elif all(isinstance(line, list) for line in lines):
        cells = lines
        known = set(automaton["states"].values())
        for i, row in enumerate(cells, start=1):
            for value in row:
                if not is_int(value) or value not in known:
                    raise ValueError(f"{where}.grid: row {i}: {value!r} is not a state integer "
                                     f"(known: {sorted(known)})")
    else:
        raise ValueError(f"{where}.grid: must be a list of strings or a list of lists of ints")

    if len(cells) != rows:
        raise ValueError(f"{where}.grid: has {len(cells)} rows, size says {rows}")
    for i, row in enumerate(cells, start=1):
        if len(row) != cols:
            raise ValueError(f"{where}.grid: row {i} has {len(row)} cells, size says {cols}")
    return np.array(cells, dtype=int)


def random_grid(seed, probabilities, automaton, rows, cols, where):
    """Each cell gets a random state with the given probabilities (same seed -> same grid)."""
    if not is_int(seed):
        raise ValueError(f"{where}.seed: must be an integer, got {seed!r}")
    if not isinstance(probabilities, dict) or not probabilities:
        raise ValueError(f"{where}.probabilities: must be a non-empty object {{\"STATE\": p}}")

    states = automaton["states"]
    for name, p in probabilities.items():
        if name not in states:
            raise ValueError(f"{where}.probabilities: unknown state {name!r} "
                             f"(known: {', '.join(states)})")
        if not isinstance(p, (int, float)) or isinstance(p, bool) or not 0 <= p <= 1:
            raise ValueError(f"{where}.probabilities.{name}: must be a number between 0 and 1, "
                             f"got {p!r}")
    total = sum(probabilities.values())
    if abs(total - 1) > 1e-6:  # small tolerance for float rounding (e.g. 0.1 + 0.2)
        raise ValueError(f"{where}.probabilities: must sum to 1, got {total}")

    values = list(states.values())
    p = np.array([probabilities.get(name, 0) for name in states], dtype=float)
    rng = np.random.default_rng(seed)
    return rng.choice(values, size=(rows, cols), p=p / p.sum()).astype(int)


def run_generations(grid, automaton, start_generation, count, store_intermediate):
    """Simulate `count` steps after `grid` (which is generation `start_generation`).

    Returns the generations to store as [{"generation": g, "grid": array}, ...]:
    all of them if store_intermediate, otherwise only the last one.
    """
    stored = []
    last = start_generation + count
    for generation in range(start_generation + 1, last + 1):
        grid = step(grid, automaton)
        if store_intermediate or generation == last:
            stored.append({"generation": generation, "grid": grid})
    return stored


def run_experiment(experiment, automaton, grid0):
    """Generation 0 plus the simulated generations (respecting store_intermediate)."""
    return [{"generation": 0, "grid": grid0}] + run_generations(
        grid0, automaton, 0, experiment["generations"], experiment["store_intermediate"])
