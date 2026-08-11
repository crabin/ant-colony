"""Repeatable headless performance benchmark."""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

from ant_foraging import Simulation, SimulationConfig


def benchmark(population: int, steps: int, seed: int) -> dict[str, int | float | str]:
    config = SimulationConfig(
        max_ants=population,
        spawn_rate=0.0,
        seed=seed,
    )
    simulation = Simulation(config, "open")
    radius = simulation.nest.radius + config.ant_radius + 1.0
    for index in range(population):
        angle = math.tau * index / population
        simulation.add_ant(
            simulation.nest.x + math.cos(angle) * radius,
            simulation.nest.y + math.sin(angle) * radius,
            angle,
        )

    start = time.perf_counter()
    simulation.run_steps(steps)
    elapsed = time.perf_counter() - start
    simulation.assert_invariants()
    ant_steps = population * steps
    return {
        "population": population,
        "steps": steps,
        "elapsed_seconds": round(elapsed, 6),
        "steps_per_second": round(steps / elapsed, 3),
        "microseconds_per_ant_step": round(elapsed * 1_000_000 / ant_steps, 3),
        "delivered_food": simulation.nest.delivered_food,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--populations", default="500,1000,2000")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    populations = [int(value) for value in args.populations.split(",")]
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "results": [benchmark(population, args.steps, args.seed) for population in populations],
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
