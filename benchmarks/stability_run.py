"""Long-running invariant and memory stability verification."""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import time
from pathlib import Path

from ant_foraging import Simulation, SimulationConfig


def resident_peak_mib() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return value / (1024 * 1024)
    return value / 1024


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=1800.0)
    parser.add_argument("--check-every", type=float, default=60.0)
    parser.add_argument("--scenario", default="open")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = SimulationConfig(seed=args.seed)
    simulation = Simulation(config, args.scenario)
    total_steps = round(args.seconds / config.fixed_dt)
    chunk_steps = max(1, round(args.check_every / config.fixed_dt))
    samples: list[dict[str, float | int]] = []
    started = time.perf_counter()
    completed = 0
    while completed < total_steps:
        count = min(chunk_steps, total_steps - completed)
        simulation.run_steps(count)
        completed += count
        simulation.assert_invariants()
        sample = {
            "simulation_time": round(simulation.metrics.simulation_time, 3),
            "ants": len(simulation.ants),
            "delivered_food": simulation.nest.delivered_food,
            "remaining_food": simulation.remaining_food,
            "peak_rss_mib": round(resident_peak_mib(), 3),
        }
        samples.append(sample)
        print(json.dumps(sample, ensure_ascii=False), flush=True)

    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pid": os.getpid(),
        "scenario": args.scenario,
        "seed": args.seed,
        "requested_seconds": args.seconds,
        "steps": total_steps,
        "wall_seconds": round(time.perf_counter() - started, 3),
        "samples": samples,
        "summary": simulation.summary(),
        "state_digest": simulation.state_digest(),
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
