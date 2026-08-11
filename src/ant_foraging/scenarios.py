"""Built-in demonstration scenarios."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .collision import CollisionMap
from .config import SimulationConfig
from .entities import CircleObstacle, FoodSource, Nest, Obstacle, RectObstacle


@dataclass(slots=True)
class Scenario:
    name: str
    title: str
    description: str
    nest: Nest
    food_sources: list[FoodSource]
    obstacles: list[Obstacle]


def clone_scenario_layout(scenario: Scenario, config: SimulationConfig) -> Scenario:
    """Create fresh runtime entities while preserving a scenario's edited geometry."""

    return Scenario(
        name=scenario.name,
        title=scenario.title,
        description=scenario.description,
        nest=Nest(
            scenario.nest.x,
            scenario.nest.y,
            scenario.nest.radius,
            config.spawn_rate,
        ),
        food_sources=[
            FoodSource(food.id, food.x, food.y, food.radius, food.initial_amount)
            for food in scenario.food_sources
        ],
        obstacles=list(scenario.obstacles),
    )


def _scaled(config: SimulationConfig, x: float, y: float) -> tuple[float, float]:
    return x * config.world_width, y * config.world_height


def open_field(config: SimulationConfig) -> Scenario:
    nx, ny = _scaled(config, 0.13, 0.50)
    fx, fy = _scaled(config, 0.84, 0.50)
    return Scenario(
        name="open",
        title="无遮挡",
        description="蚁穴和食物之间没有障碍，用于观察路径从探索到收敛。",
        nest=Nest(nx, ny, 24.0, config.spawn_rate),
        food_sources=[FoodSource(1, fx, fy, 30.0, 800)],
        obstacles=[],
    )


def wall_detour(config: SimulationConfig) -> Scenario:
    nx, ny = _scaled(config, 0.12, 0.50)
    fx, fy = _scaled(config, 0.87, 0.50)
    wall_x = config.world_width * 0.48
    wall_y = config.world_height * 0.16
    wall_h = config.world_height * 0.68
    return Scenario(
        name="wall",
        title="单墙绕行",
        description="中央长墙迫使蚂蚁从上方或下方绕行。",
        nest=Nest(nx, ny, 24.0, config.spawn_rate),
        food_sources=[FoodSource(1, fx, fy, 30.0, 900)],
        obstacles=[RectObstacle(1, wall_x, wall_y, 30.0, wall_h)],
    )


def double_path(config: SimulationConfig) -> Scenario:
    nx, ny = _scaled(config, 0.11, 0.56)
    fx, fy = _scaled(config, 0.88, 0.36)
    return Scenario(
        name="double",
        title="双路径",
        description="偏置墙体形成长短两条通路，用于观察群体路径偏好。",
        nest=Nest(nx, ny, 24.0, config.spawn_rate),
        food_sources=[FoodSource(1, fx, fy, 30.0, 1000)],
        obstacles=[
            RectObstacle(
                1,
                config.world_width * 0.34,
                config.world_height * 0.29,
                config.world_width * 0.33,
                config.world_height * 0.33,
            ),
            CircleObstacle(
                2,
                config.world_width * 0.72,
                config.world_height * 0.70,
                38.0,
            ),
        ],
    )


_SCENARIOS = {
    "open": open_field,
    "wall": wall_detour,
    "double": double_path,
}


def scenario_names() -> tuple[str, ...]:
    return tuple(_SCENARIOS)


def create_scenario(name: str, config: SimulationConfig) -> Scenario:
    try:
        factory = _SCENARIOS[name]
    except KeyError as exc:
        choices = ", ".join(_SCENARIOS)
        raise ValueError(f"unknown scenario {name!r}; expected one of: {choices}") from exc
    scenario = factory(config)
    validate_scenario(scenario, config)
    return scenario


def validate_scenario(scenario: Scenario, config: SimulationConfig) -> None:
    for obstacle in scenario.obstacles:
        if obstacle.contains(scenario.nest.x, scenario.nest.y, scenario.nest.radius):
            raise ValueError("nest overlaps an obstacle")
        for food in scenario.food_sources:
            if obstacle.contains(food.x, food.y, food.radius):
                raise ValueError(f"food source {food.id} overlaps an obstacle")
    for x, y, radius, label in [
        (scenario.nest.x, scenario.nest.y, scenario.nest.radius, "nest"),
        *[(food.x, food.y, food.radius, f"food {food.id}") for food in scenario.food_sources],
    ]:
        if x - radius < 0 or y - radius < 0:
            raise ValueError(f"{label} extends beyond the world")
        if x + radius >= config.world_width or y + radius >= config.world_height:
            raise ValueError(f"{label} extends beyond the world")
    collision = CollisionMap(
        config.world_width,
        config.world_height,
        config.cell_size,
        scenario.obstacles,
    )
    spawn_radius = scenario.nest.radius + config.ant_radius + 1.0
    has_spawn_direction = any(
        collision.is_position_free(
            scenario.nest.x + math.cos(angle) * spawn_radius,
            scenario.nest.y + math.sin(angle) * spawn_radius,
            config.ant_radius,
        )
        for angle in (math.tau * index / 72 for index in range(72))
    )
    if not has_spawn_direction:
        raise ValueError("nest has no passable spawn direction")
