"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import SimulationConfig
from .scenarios import scenario_names
from .simulation import Simulation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ant-colony foraging simulation")
    parser.add_argument("--config", type=Path, help="load simulation parameters from JSON")
    parser.add_argument("--save-config", type=Path, help="write the effective parameters as JSON")
    parser.add_argument("--scenario", choices=scenario_names(), default="open")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-ants", type=int)
    parser.add_argument("--spawn-rate", type=float)
    parser.add_argument("--headless", action="store_true", help="run without opening a window")
    parser.add_argument("--steps", type=int, default=0, help="headless fixed steps")
    parser.add_argument("--seconds", type=float, default=0.0, help="headless simulated seconds")
    parser.add_argument("--json", action="store_true", help="print headless summary as JSON")
    parser.add_argument("--debug-checks", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = SimulationConfig.load_json(args.config) if args.config else SimulationConfig()
    overrides = {
        name: value
        for name, value in {
            "seed": args.seed,
            "max_ants": args.max_ants,
            "spawn_rate": args.spawn_rate,
        }.items()
        if value is not None
    }
    if args.debug_checks:
        overrides["debug_checks"] = True
    if overrides:
        config = config.copy(**overrides)
    if args.save_config:
        config.save_json(args.save_config)

    if not args.headless:
        from .app import run_app

        return run_app(config, args.scenario)

    steps = args.steps
    if args.seconds > 0.0:
        steps = round(args.seconds / config.fixed_dt)
    if steps < 0:
        raise SystemExit("--steps cannot be negative")
    simulation = Simulation(config, args.scenario)
    simulation.run_steps(steps)
    simulation.assert_invariants()
    summary = simulation.summary()
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    else:
        for key, value in summary.items():
            print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
