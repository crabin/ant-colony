"""Run every built-in scenario with the default-sized configuration."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

from ant_foraging import Simulation, SimulationConfig
from ant_foraging.scenarios import scenario_names


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=180.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    results: list[dict[str, int | float | str | None]] = []
    started = time.perf_counter()
    for index, name in enumerate(scenario_names(), start=1):
        config = SimulationConfig(seed=index)
        simulation = Simulation(config, name)
        simulation.run_steps(round(args.seconds / config.fixed_dt))
        simulation.assert_invariants()
        summary = simulation.summary()
        if simulation.nest.delivered_food <= 0:
            raise RuntimeError(f"scenario {name} produced no delivery")
        results.append(summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)

    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "seconds_per_scenario": args.seconds,
        "wall_seconds": round(time.perf_counter() - started, 3),
        "results": results,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
