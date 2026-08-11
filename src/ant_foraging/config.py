"""Configuration model for the ant-foraging simulation."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class SimulationConfig:
    """Validated simulation and presentation parameters.

    Angles exposed to users are stored in degrees. Domain code uses the radian
    conversion properties so configuration files remain easy to understand.
    """

    world_width: int = 960
    world_height: int = 720
    panel_width: int = 300
    render_fps: int = 60
    fixed_dt: float = 1.0 / 60.0
    field_update_hz: float = 20.0
    cell_size: int = 4

    max_ants: int = 500
    spawn_rate: float = 25.0
    ant_radius: float = 2.0
    ant_speed: float = 45.0
    max_turn_rate_degrees: float = 180.0
    sensor_distance: float = 12.0
    sensor_angle_degrees: float = 35.0
    random_turn_rate_degrees: float = 55.0
    wander_memory: float = 0.92

    pheromone_alpha: float = 1.5
    pheromone_weight: float = 3.0
    pheromone_threshold: float = 0.01
    softmax_temperature: float = 0.7
    inertia_bonus: float = 0.25
    exploration_epsilon: float = 0.08

    home_deposit_rate: float = 7.0
    food_deposit_rate: float = 11.0
    home_budget_initial: float = 1.0
    food_budget_initial: float = 1.0
    budget_decay_per_pixel: float = 0.0012
    pheromone_max: float = 100.0
    pheromone_cutoff: float = 1.0e-4
    evaporation_rate: float = 0.10
    diffusion_rate: float = 3.0

    collision_retry_degrees: tuple[float, ...] = (
        30.0,
        -30.0,
        60.0,
        -60.0,
        90.0,
        -90.0,
        180.0,
    )
    stuck_threshold: int = 20
    escape_duration: int = 45
    escape_noise_multiplier: float = 3.0
    homing_fallback_strength: float = 0.22
    homing_fallback_delay: float = 4.0

    max_frame_dt: float = 0.25
    max_catchup_steps: int = 8
    seed: int = 1
    debug_checks: bool = False

    def __post_init__(self) -> None:
        self.validate()

    @property
    def sensor_angle(self) -> float:
        return math.radians(self.sensor_angle_degrees)

    @property
    def max_turn_rate(self) -> float:
        return math.radians(self.max_turn_rate_degrees)

    @property
    def random_turn_rate(self) -> float:
        return math.radians(self.random_turn_rate_degrees)

    @property
    def field_dt(self) -> float:
        return 1.0 / self.field_update_hz

    @property
    def window_size(self) -> tuple[int, int]:
        return self.world_width + self.panel_width, self.world_height

    def copy(self, **changes: object) -> SimulationConfig:
        """Return an independently validated configuration copy."""

        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable configuration mapping."""

        data = asdict(self)
        data["collision_retry_degrees"] = list(self.collision_retry_degrees)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimulationConfig:
        """Build a config while rejecting misspelled or unsupported keys."""

        allowed = {item.name for item in fields(cls)}
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(f"unknown configuration fields: {', '.join(unknown)}")
        normalized = dict(data)
        if "collision_retry_degrees" in normalized:
            normalized["collision_retry_degrees"] = tuple(normalized["collision_retry_degrees"])
        return cls(**normalized)

    @classmethod
    def load_json(cls, path: str | Path) -> SimulationConfig:
        source = Path(path)
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON configuration {source}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("configuration root must be a JSON object")
        return cls.from_dict(data)

    def save_json(self, path: str | Path) -> None:
        target = Path(path)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def validate(self) -> None:
        """Reject values that can make the simulation invalid or unstable."""

        if self.world_width < 320 or self.world_height < 240:
            raise ValueError("world dimensions must be at least 320x240")
        if not 160 <= self.panel_width <= 600:
            raise ValueError("panel_width must be between 160 and 600")
        if not 15 <= self.render_fps <= 240:
            raise ValueError("render_fps must be between 15 and 240")
        if not 1.0 / 240.0 <= self.fixed_dt <= 1.0 / 10.0:
            raise ValueError("fixed_dt must be between 1/240 and 1/10 seconds")
        if not 1.0 <= self.field_update_hz <= 240.0:
            raise ValueError("field_update_hz must be between 1 and 240")
        if not 1 <= self.cell_size <= 32:
            raise ValueError("cell_size must be between 1 and 32")
        if not 1 <= self.max_ants <= 100_000:
            raise ValueError("max_ants must be between 1 and 100000")
        if not 0.0 <= self.spawn_rate <= 10_000.0:
            raise ValueError("spawn_rate must be between 0 and 10000")
        if not 0.1 <= self.ant_radius <= 20.0:
            raise ValueError("ant_radius must be between 0.1 and 20")
        if not 0.0 < self.ant_speed <= 2_000.0:
            raise ValueError("ant_speed must be positive and at most 2000")
        if not 0.0 < self.max_turn_rate_degrees <= 2_000.0:
            raise ValueError("max_turn_rate_degrees must be in (0, 2000]")
        if not 0.0 < self.sensor_distance <= 200.0:
            raise ValueError("sensor_distance must be in (0, 200]")
        if not 0.0 < self.sensor_angle_degrees < 180.0:
            raise ValueError("sensor_angle_degrees must be in (0, 180)")
        if not 0.0 <= self.random_turn_rate_degrees <= 2_000.0:
            raise ValueError("random_turn_rate_degrees must be between 0 and 2000")
        if not 0.0 <= self.wander_memory < 1.0:
            raise ValueError("wander_memory must be in [0, 1)")
        if not 0.1 <= self.pheromone_alpha <= 8.0:
            raise ValueError("pheromone_alpha must be between 0.1 and 8")
        if self.pheromone_weight < 0.0:
            raise ValueError("pheromone_weight cannot be negative")
        if self.pheromone_threshold < 0.0:
            raise ValueError("pheromone_threshold cannot be negative")
        if self.softmax_temperature <= 0.0:
            raise ValueError("softmax_temperature must be positive")
        if self.exploration_epsilon <= 0.0:
            raise ValueError("exploration_epsilon must be positive")
        if self.home_deposit_rate < 0.0 or self.food_deposit_rate < 0.0:
            raise ValueError("deposit rates cannot be negative")
        if self.home_budget_initial <= 0.0 or self.food_budget_initial <= 0.0:
            raise ValueError("pheromone budgets must be positive")
        if self.budget_decay_per_pixel < 0.0:
            raise ValueError("budget_decay_per_pixel cannot be negative")
        if self.pheromone_max <= 0.0:
            raise ValueError("pheromone_max must be positive")
        if not 0.0 <= self.pheromone_cutoff < self.pheromone_max:
            raise ValueError("pheromone_cutoff must be in [0, pheromone_max)")
        if self.evaporation_rate < 0.0 or self.diffusion_rate < 0.0:
            raise ValueError("field rates cannot be negative")
        if self.stuck_threshold < 1 or self.escape_duration < 1:
            raise ValueError("stuck and escape thresholds must be positive")
        if self.escape_noise_multiplier < 1.0:
            raise ValueError("escape_noise_multiplier must be at least 1")
        if not 0.0 <= self.homing_fallback_strength <= 1.0:
            raise ValueError("homing_fallback_strength must be in [0, 1]")
        if self.homing_fallback_delay < 0.0:
            raise ValueError("homing_fallback_delay cannot be negative")
        if self.max_frame_dt <= 0.0 or self.max_catchup_steps < 1:
            raise ValueError("frame catch-up limits must be positive")
        if not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("seed must be a 32-bit unsigned integer")
