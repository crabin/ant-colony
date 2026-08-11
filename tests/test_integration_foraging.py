import pytest

from ant_foraging import Simulation, SimulationConfig


def integration_config(seed: int = 1, **changes: object) -> SimulationConfig:
    return SimulationConfig(
        world_width=400,
        world_height=240,
        panel_width=200,
        max_ants=120,
        spawn_rate=30,
        ant_speed=60,
        seed=seed,
        debug_checks=True,
        **changes,
    )


def test_open_field_completes_foraging_cycle() -> None:
    simulation = Simulation(integration_config(), "open")
    simulation.run_steps(60 * 35)
    simulation.assert_invariants()
    assert simulation.nest.delivered_food > 0
    assert simulation.home_field.total > 0
    assert simulation.food_field.total > 0


@pytest.mark.slow
def test_wall_scenario_eventually_delivers_without_crossing_wall() -> None:
    simulation = Simulation(integration_config(seed=4), "wall")
    simulation.run_steps(60 * 90)
    simulation.assert_invariants()
    assert simulation.nest.delivered_food > 0


@pytest.mark.slow
def test_food_pheromone_improves_median_delivery() -> None:
    enabled: list[int] = []
    disabled: list[int] = []
    for seed in range(1, 6):
        with_pheromone = Simulation(integration_config(seed=seed), "open")
        without_pheromone = Simulation(
            integration_config(seed=seed, food_deposit_rate=0.0),
            "open",
        )
        with_pheromone.run_steps(60 * 45)
        without_pheromone.run_steps(60 * 45)
        enabled.append(with_pheromone.nest.delivered_food)
        disabled.append(without_pheromone.nest.delivered_food)
    assert sorted(enabled)[len(enabled) // 2] > sorted(disabled)[len(disabled) // 2]


@pytest.mark.slow
def test_double_path_scenario_eventually_delivers() -> None:
    simulation = Simulation(integration_config(seed=3), "double")
    simulation.run_steps(60 * 90)
    simulation.assert_invariants()
    assert simulation.nest.delivered_food > 0


def test_pheromone_trails_fade_after_deposits_stop() -> None:
    simulation = Simulation(integration_config(seed=8), "open")
    simulation.home_field.deposit(200.0, 120.0, 50.0)
    simulation.food_field.deposit(210.0, 120.0, 50.0)
    simulation.home_field.update(simulation.config.field_dt, 0.0, 0.0)
    simulation.food_field.update(simulation.config.field_dt, 0.0, 0.0)
    before_home = simulation.home_field.total
    before_food = simulation.food_field.total
    simulation.ants.clear()
    simulation.update_config(spawn_rate=0.0)
    simulation.run_steps(60 * 30)
    assert simulation.home_field.total < before_home * 0.1
    assert simulation.food_field.total < before_food * 0.1
