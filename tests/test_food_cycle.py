import math

from ant_foraging import Simulation, SimulationConfig
from ant_foraging.entities import AntState


def compact_config(**changes: object) -> SimulationConfig:
    return SimulationConfig(
        world_width=400,
        world_height=240,
        panel_width=200,
        max_ants=10,
        spawn_rate=0,
        ant_speed=1.0,
        **changes,
    )


def test_pickup_and_delivery_preserve_food() -> None:
    simulation = Simulation(compact_config(), "open")
    food = simulation.food_sources[0]
    food.initial_amount = 1
    food.remaining = 1
    simulation._initial_food = 1
    ant = simulation.add_ant(food.x - 1.0, food.y, 0.0)
    simulation.step()
    assert ant.state is AntState.RETURNING
    assert ant.carrying_food
    assert food.remaining == 0

    ant.x = simulation.nest.x + simulation.nest.radius - 1.0
    ant.y = simulation.nest.y
    ant.heading = math.pi
    simulation.step()
    assert ant.state is AntState.SEARCHING
    assert not ant.carrying_food
    assert simulation.nest.delivered_food == 1
    simulation.assert_invariants()


def test_only_one_ant_can_take_last_food_unit() -> None:
    simulation = Simulation(compact_config(), "open")
    food = simulation.food_sources[0]
    food.initial_amount = 1
    food.remaining = 1
    simulation._initial_food = 1
    simulation.add_ant(food.x, food.y, 0.0)
    simulation.add_ant(food.x, food.y, 0.0)
    simulation.step()
    assert simulation.carrying_food == 1
    assert food.remaining == 0
    simulation.assert_invariants()


def test_lowering_population_cap_does_not_delete_existing_ants() -> None:
    simulation = Simulation(compact_config(), "open")
    for index in range(3):
        simulation.add_ant(simulation.nest.x + 30 + index, simulation.nest.y, 0.0)
    simulation.update_config(max_ants=1)
    simulation.step()
    assert len(simulation.ants) == 3
    simulation.assert_invariants()
