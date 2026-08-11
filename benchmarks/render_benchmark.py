"""Pygame application-loop throughput benchmark using SDL's dummy driver."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame

from ant_foraging.app import AntForagingApp
from ant_foraging.config import SimulationConfig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--population", type=int, default=500)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    config = SimulationConfig(max_ants=args.population, spawn_rate=0.0)
    app = AntForagingApp(config)
    radius = app.simulation.nest.radius + config.ant_radius + 1.0
    for index in range(args.population):
        angle = math.tau * index / args.population
        app.simulation.add_ant(
            app.simulation.nest.x + math.cos(angle) * radius,
            app.simulation.nest.y + math.sin(angle) * radius,
            angle,
        )

    started = time.perf_counter()
    for _ in range(args.frames):
        app._advance(config.fixed_dt)
        app.draw()
    elapsed = time.perf_counter() - started
    app.simulation.assert_invariants()
    pygame.quit()
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "driver": "dummy",
        "resolution": list(config.window_size),
        "population": args.population,
        "frames": args.frames,
        "elapsed_seconds": round(elapsed, 6),
        "frames_per_second": round(args.frames / elapsed, 3),
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
