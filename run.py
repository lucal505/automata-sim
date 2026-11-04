"""
    python run.py experiments/forest_fire_example.json
    python run.py --resume runs/forest_fire_run1.json --generations 5
"""

import argparse
import sys

from cellab.engine import load_automaton
from cellab.experiment import load_experiment, run_experiment
from cellab.storage import resume_run, save_run
from cellab.textgrid import grid_to_text

MAX_PRINTED = 10  # print at most this many generations


def print_generations(generations, automaton):
    for g in generations[:MAX_PRINTED]:
        print(f"generation {g['generation']}")
        print(grid_to_text(g["grid"], automaton))
        print()
    if len(generations) > MAX_PRINTED:
        hidden = len(generations) - MAX_PRINTED
        print(f"... {hidden} more stored generation(s), up to generation "
              f"{generations[-1]['generation']}\n")


def main():
    parser = argparse.ArgumentParser(description="CelLab: simulate a cellular automaton.")
    parser.add_argument("experiment", nargs="?", help="experiment JSON file to run")
    parser.add_argument("--resume", metavar="RUN_FILE", help="run file to continue")
    parser.add_argument("--generations", type=int, help="extra generations (with --resume)")
    args = parser.parse_args()

    if (args.experiment is None) == (args.resume is None):
        parser.error("give either an experiment file or --resume RUN_FILE")
    if args.resume and args.generations is None:
        parser.error("--resume needs --generations N")
    if args.experiment and args.generations is not None:
        parser.error("--generations is only used with --resume")

    try:
        if args.experiment:
            experiment, automaton, grid0 = load_experiment(args.experiment)
            generations = run_experiment(experiment, automaton, grid0)
            path = save_run(experiment["output"], automaton, experiment, generations)
        else:
            run = resume_run(args.resume, args.generations)
            automaton = load_automaton(run["automaton_path"])
            generations, path = run["generations"], args.resume
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"{automaton['name']}: {len(generations)} stored generation(s)\n")
    print_generations(generations, automaton)
    print(f"Run saved to {path}")


if __name__ == "__main__":
    main()
