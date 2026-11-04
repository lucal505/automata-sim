"""What an automaton is and how one step works.

- load_automaton(path): read + validate an automaton JSON file.
- step(grid, automaton): compute the next generation (pure function).
- grid_hash(grid): short fingerprint of a grid (later: stable states / cycles).

This module knows nothing about experiments, runs, or run files.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Neighborhoods: (row offset, column offset) of every neighbor of a cell.
# ---------------------------------------------------------------------------
NEIGHBORHOODS = {
    "moore": [(-1, -1), (-1, 0), (-1, 1),
              (0, -1),           (0, 1),
              (1, -1),  (1, 0),  (1, 1)],
    "von_neumann": [(-1, 0), (0, -1), (0, 1), (1, 0)],
}


# ---------------------------------------------------------------------------
# Boundaries: each one adds a temporary 1-cell border around the grid.
# The border is only used to look up neighbors; it is never stored.
# ---------------------------------------------------------------------------
OUTSIDE = -1  # border value for boundary "none": matches no state, so it is never counted


def pad_none(grid, boundary, states):
    """No neighbors outside the grid: the border holds a value that is no state."""
    return np.pad(grid, 1, mode="constant", constant_values=OUTSIDE)


def pad_constant(grid, boundary, states):
    """Cells outside the grid count as the state named in boundary["value"]."""
    return np.pad(grid, 1, mode="constant", constant_values=states[boundary["value"]])


def pad_wrap(grid, boundary, states):
    """Torus: the border is copied from the opposite edges."""
    return np.pad(grid, 1, mode="wrap")


# type -> pad function + extra fields (field name -> kind of value, see check_field)
BOUNDARIES = {
    "none":     {"pad": pad_none,     "fields": {}},
    "constant": {"pad": pad_constant, "fields": {"value": "state"}},
    "wrap":     {"pad": pad_wrap,     "fields": {}},
}


# ---------------------------------------------------------------------------
# Conditions: each one returns a boolean array (True = condition holds there).
# ---------------------------------------------------------------------------
OPERATORS = {
    "==": np.equal,
    "!=": np.not_equal,
    ">=": np.greater_equal,
    "<=": np.less_equal,
    ">": np.greater,
    "<": np.less,
}


def count_neighbors(padded, shape, offsets, state):
    """For every cell, count the neighbors (in the padded grid) equal to `state`."""
    rows, cols = shape
    counts = np.zeros(shape, dtype=int)
    for dr, dc in offsets:
        # The original cell (r, c) sits at (r + 1, c + 1) in the padded grid.
        shifted = padded[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
        counts += (shifted == state)
    return counts


def condition_always(grid, padded, condition, automaton):
    return np.ones(grid.shape, dtype=bool)


def condition_neighbor_count(grid, padded, condition, automaton):
    offsets = NEIGHBORHOODS[automaton["neighborhood"]]
    target = automaton["states"][condition["target_state"]]
    counts = count_neighbors(padded, grid.shape, offsets, target)
    return OPERATORS[condition["operator"]](counts, condition["value"])


# type -> mask function + extra fields (field name -> kind of value, see check_field)
CONDITIONS = {
    "always": {"mask": condition_always, "fields": {}},
    "neighbor_count": {"mask": condition_neighbor_count,
                       "fields": {"target_state": "state", "operator": "operator", "value": "count"}},
}


# ---------------------------------------------------------------------------
# One step
# ---------------------------------------------------------------------------
def step(grid, automaton):
    """Return the next generation. The input grid is never modified.

    Every new value is computed from the old grid. For each cell the first rule
    (in order) whose current_state matches and whose condition holds decides the
    new state; if no rule matches, the cell keeps its state.
    """
    states = automaton["states"]
    boundary = automaton["boundary"]
    padded = BOUNDARIES[boundary["type"]]["pad"](grid, boundary, states)

    new_grid = grid.copy()
    decided = np.zeros(grid.shape, dtype=bool)  # cells already changed by an earlier rule
    for rule in automaton["rules"]:
        condition = rule["condition"]
        fires = (grid == states[rule["current_state"]]) & ~decided
        fires &= CONDITIONS[condition["type"]]["mask"](grid, padded, condition, automaton)
        new_grid[fires] = states[rule["next_state"]]
        decided |= fires
    return new_grid


def grid_hash(grid):
    """SHA-1 of the grid's shape and contents (same grid -> same hash)."""
    data = np.ascontiguousarray(grid, dtype=np.int64)
    return hashlib.sha1(str(data.shape).encode() + data.tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------
AUTOMATON_FIELDS = {"name", "dimensions", "neighborhood", "boundary", "states", "symbols", "rules"}
AUTOMATON_REQUIRED = AUTOMATON_FIELDS - {"symbols"}
RULE_FIELDS = {"current_state", "condition", "next_state"}
ALLOWED_DIMENSIONS = [2]


def read_json(path):
    """Read a JSON file; raise ValueError with a readable message on problems."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"file not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: invalid JSON (line {e.lineno}, column {e.colno}): {e.msg}")


def is_int(value):
    """True for real ints (JSON true/false are not accepted as numbers)."""
    return isinstance(value, int) and not isinstance(value, bool)


def check_fields(obj, required, allowed, where):
    """Check that obj is a JSON object with all required and no unknown fields."""
    if not isinstance(obj, dict):
        raise ValueError(f"{where}: must be a JSON object")
    missing = [f for f in sorted(required) if f not in obj]
    if missing:
        raise ValueError(f"{where}: missing required field(s): {', '.join(missing)}")
    unknown = [f for f in obj if f not in allowed]
    if unknown:
        raise ValueError(f"{where}: unknown field(s): {', '.join(unknown)} "
                         f"(allowed: {', '.join(sorted(allowed))})")


def check_choice(value, allowed, where):
    if value not in allowed:
        raise ValueError(f"{where}: {value!r} is not allowed "
                         f"(allowed: {', '.join(repr(a) for a in allowed)})")


def check_state_name(value, states, where):
    if not isinstance(value, str) or value not in states:
        raise ValueError(f"{where}: unknown state {value!r} (known: {', '.join(states)})")


def check_field(value, kind, states, where):
    """Check one extra field of a boundary/condition by its kind."""
    if kind == "state":
        check_state_name(value, states, where)
    elif kind == "operator":
        check_choice(value, list(OPERATORS), where)
    elif kind == "count":
        if not is_int(value) or value < 0:
            raise ValueError(f"{where}: must be an integer >= 0, got {value!r}")
    else:
        raise ValueError(f"{where}: unknown field kind {kind!r}")  # programming error


def check_typed_object(obj, types, states, where):
    """Validate a {"type": ..., extra fields...} object against a BOUNDARIES/CONDITIONS table."""
    if not isinstance(obj, dict):
        raise ValueError(f"{where}: must be a JSON object")
    if "type" not in obj:
        raise ValueError(f"{where}: missing required field: type")
    check_choice(obj["type"], list(types), f"{where}.type")
    extra = types[obj["type"]]["fields"]
    check_fields(obj, {"type", *extra}, {"type", *extra}, f"{where} ({obj['type']})")
    for field, kind in extra.items():
        check_field(obj[field], kind, states, f"{where}.{field}")


def validate_automaton(data, where="automaton"):
    """Raise ValueError naming the first problem found; return None if the automaton is valid."""
    check_fields(data, AUTOMATON_REQUIRED, AUTOMATON_FIELDS, where)

    if not isinstance(data["name"], str) or not data["name"].strip():
        raise ValueError(f"{where}: name must be a non-empty string")
    check_choice(data["dimensions"], ALLOWED_DIMENSIONS, f"{where}: dimensions")
    check_choice(data["neighborhood"], list(NEIGHBORHOODS), f"{where}: neighborhood")

    # states
    states = data["states"]
    if not isinstance(states, dict) or len(states) < 2:
        raise ValueError(f"{where}: states must be an object with at least 2 entries")
    for name, number in states.items():
        if not name.strip():
            raise ValueError(f"{where}: states: state names must be non-empty")
        if not is_int(number) or number < 0:
            raise ValueError(f"{where}: states.{name}: must be an integer >= 0, got {number!r}")
    numbers = list(states.values())
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"{where}: states: duplicate state integers {numbers}")

    # symbols (optional): exactly one unique, single, non-space character per state
    if "symbols" in data:
        symbols = data["symbols"]
        if not isinstance(symbols, dict):
            raise ValueError(f"{where}: symbols must be a JSON object")
        for name, symbol in symbols.items():
            check_state_name(name, states, f"{where}: symbols")
            if not isinstance(symbol, str) or len(symbol) != 1 or symbol.isspace():
                raise ValueError(f"{where}: symbols.{name}: must be a single non-space "
                                 f"character, got {symbol!r}")
        missing = [name for name in states if name not in symbols]
        if missing:
            raise ValueError(f"{where}: symbols: missing symbol for state(s) {', '.join(missing)}")
        if len(set(symbols.values())) != len(symbols):
            raise ValueError(f"{where}: symbols: duplicate symbols {list(symbols.values())}")

    check_typed_object(data["boundary"], BOUNDARIES, states, f"{where}: boundary")

    # rules
    rules = data["rules"]
    if not isinstance(rules, list) or not rules:
        raise ValueError(f"{where}: rules must be a non-empty list")
    for i, rule in enumerate(rules, start=1):
        rule_where = f"{where}: rule {i}"
        check_fields(rule, RULE_FIELDS, RULE_FIELDS, rule_where)
        check_state_name(rule["current_state"], states, f"{rule_where}.current_state")
        check_state_name(rule["next_state"], states, f"{rule_where}.next_state")
        check_typed_object(rule["condition"], CONDITIONS, states, f"{rule_where}.condition")


def load_automaton(path):
    """Read and validate an automaton JSON file; return it as a dict."""
    data = read_json(path)
    validate_automaton(data, where=str(path))
    return data
