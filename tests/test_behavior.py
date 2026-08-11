import math

import numpy as np

from ant_foraging.behavior import choose_steering, read_probes, signed_angle_delta
from ant_foraging.collision import CollisionMap
from ant_foraging.config import SimulationConfig
from ant_foraging.entities import Ant, Nest
from ant_foraging.fields import PheromoneField


def test_probe_positions_match_angles() -> None:
    config = SimulationConfig(world_width=320, world_height=240, panel_width=200)
    collision = CollisionMap(320, 240, config.cell_size)
    field = PheromoneField(
        320,
        240,
        config.cell_size,
        collision.blocked,
        max_value=100,
        cutoff=0,
    )
    ant = Ant(1, 100.0, 100.0, 0.0)
    left, front, right = read_probes(ant, field, collision, config)
    assert front.x == 100.0 + config.sensor_distance
    assert front.y == 100.0
    assert left.y < front.y < right.y


def test_high_right_signal_biases_mean_turn_right() -> None:
    config = SimulationConfig(
        world_width=320,
        world_height=240,
        panel_width=200,
        max_turn_rate_degrees=1000,
        random_turn_rate_degrees=0,
    )
    collision = CollisionMap(320, 240, config.cell_size)
    field = PheromoneField(
        320,
        240,
        config.cell_size,
        collision.blocked,
        max_value=100,
        cutoff=0,
    )
    ant = Ant(1, 100.0, 100.0, 0.0)
    right_angle = ant.heading + config.sensor_angle
    field.deposit(
        ant.x + math.cos(right_angle) * config.sensor_distance,
        ant.y + math.sin(right_angle) * config.sensor_distance,
        50.0,
    )
    field.update(config.field_dt, 0.0, 0.0)
    deltas = []
    for seed in range(100):
        candidate = Ant(1, 100.0, 100.0, 0.0)
        decision = choose_steering(
            candidate,
            field,
            collision,
            Nest(50, 100, 10, 0),
            config,
            np.random.default_rng(seed),
            0.1,
        )
        deltas.append(signed_angle_delta(decision.desired_heading, candidate.heading))
    assert np.mean(deltas) > 0.15
