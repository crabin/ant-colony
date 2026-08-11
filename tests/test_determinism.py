from ant_foraging import Simulation, SimulationConfig


def make_config(seed: int) -> SimulationConfig:
    return SimulationConfig(
        world_width=400,
        world_height=240,
        panel_width=200,
        max_ants=40,
        spawn_rate=20,
        seed=seed,
    )


def test_same_seed_and_steps_have_same_digest() -> None:
    first = Simulation(make_config(123), "wall")
    second = Simulation(make_config(123), "wall")
    first.run_steps(600)
    second.run_steps(600)
    assert first.state_digest() == second.state_digest()


def test_different_seed_changes_state() -> None:
    first = Simulation(make_config(123))
    second = Simulation(make_config(124))
    first.run_steps(200)
    second.run_steps(200)
    assert first.state_digest() != second.state_digest()


def test_reset_with_same_seed_replays_state() -> None:
    simulation = Simulation(make_config(77), "double")
    simulation.run_steps(400)
    expected = simulation.state_digest()
    simulation.reset()
    simulation.run_steps(400)
    assert simulation.state_digest() == expected
