"""Create deterministic screenshots for all built-in scenarios."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame

from ant_foraging.app import AntForagingApp
from ant_foraging.config import SimulationConfig
from ant_foraging.entities import AntState
from ant_foraging.renderer import PheromoneLayer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/screenshots"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    durations = {"open": 60.0, "wall": 90.0, "double": 90.0}
    for seed, (scenario, seconds) in enumerate(durations.items(), start=1):
        app = AntForagingApp(SimulationConfig(seed=seed), scenario)
        app.simulation.run_steps(round(seconds / app.config.fixed_dt))
        app.layer = PheromoneLayer.BOTH
        app.debug = True
        selected = next(
            (ant for ant in app.simulation.ants if ant.state is AntState.RETURNING),
            app.simulation.ants[0] if app.simulation.ants else None,
        )
        app.selected_ant_id = selected.id if selected is not None else None
        app.draw()
        path = args.output_dir / f"{scenario}.png"
        pygame.image.save(app.screen, path)
        print(f"{scenario}: {path} ({app.simulation.summary()})", flush=True)
        pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
