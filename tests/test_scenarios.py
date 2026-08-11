import pytest

from ant_foraging.collision import CollisionMap
from ant_foraging.config import SimulationConfig
from ant_foraging.scenarios import create_scenario, scenario_names


def test_all_builtin_scenarios_are_valid_and_entities_are_free() -> None:
    config = SimulationConfig(world_width=640, world_height=480, panel_width=240)
    assert scenario_names() == ("open", "wall", "double")
    for name in scenario_names():
        scenario = create_scenario(name, config)
        collision = CollisionMap(
            config.world_width,
            config.world_height,
            config.cell_size,
            scenario.obstacles,
        )
        assert collision.is_position_free(scenario.nest.x, scenario.nest.y, scenario.nest.radius)
        for food in scenario.food_sources:
            assert collision.is_position_free(food.x, food.y, food.radius)


def test_unknown_scenario_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown scenario"):
        create_scenario("missing", SimulationConfig())
