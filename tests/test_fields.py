import numpy as np
import pytest

from ant_foraging.fields import PheromoneField


def make_field(width: int = 40, height: int = 32, cell: int = 4) -> PheromoneField:
    blocked = np.zeros((height // cell, width // cell), dtype=np.bool_)
    return PheromoneField(width, height, cell, blocked, max_value=100.0, cutoff=0.0)


def test_bilinear_deposit_preserves_amount() -> None:
    field = make_field()
    accepted = field.deposit(13.2, 15.7, 7.5)
    assert accepted == pytest.approx(7.5)
    assert float(field.pending.sum()) == pytest.approx(7.5, rel=1e-6)


def test_diffusion_without_evaporation_preserves_mass_at_world_boundary() -> None:
    field = make_field()
    field.deposit(1.0, 1.0, 10.0)
    field.update(0.05, diffusion_rate=3.0, evaporation_rate=0.0)
    before = field.total
    for _ in range(20):
        field.update(0.05, diffusion_rate=3.0, evaporation_rate=0.0)
    assert field.total == pytest.approx(before, rel=1e-5)


def test_evaporation_never_increases_mass() -> None:
    field = make_field()
    field.deposit(20.0, 16.0, 10.0)
    field.update(0.05, diffusion_rate=0.0, evaporation_rate=0.5)
    before = field.total
    field.update(1.0, diffusion_rate=0.0, evaporation_rate=0.5)
    assert field.total < before


def test_left_edge_does_not_wrap_to_right_edge() -> None:
    field = make_field()
    field.deposit(1.0, 16.0, 10.0)
    field.update(0.1, diffusion_rate=10.0, evaporation_rate=0.0)
    assert np.all(field.values[:, -1] == 0.0)


def test_obstacle_blocks_deposit_and_one_step_diffusion() -> None:
    blocked = np.zeros((8, 10), dtype=np.bool_)
    blocked[:, 5] = True
    field = PheromoneField(40, 32, 4, blocked, max_value=100.0, cutoff=0.0)
    assert field.deposit(22.0, 16.0, 10.0) == 0.0
    field.deposit(17.0, 16.0, 10.0)
    field.update(0.1, diffusion_rate=10.0, evaporation_rate=0.0)
    assert np.all(field.values[:, 5:] == 0.0)
    assert field.values.dtype == np.float32


def test_evaporation_uses_per_second_rate() -> None:
    first = make_field()
    second = make_field()
    for field in (first, second):
        field.deposit(20.0, 16.0, 10.0)
        field.update(0.01, diffusion_rate=0.0, evaporation_rate=0.0)
    first.update(1.0, diffusion_rate=0.0, evaporation_rate=0.4)
    second.update(0.5, diffusion_rate=0.0, evaporation_rate=0.4)
    second.update(0.5, diffusion_rate=0.0, evaporation_rate=0.4)
    assert np.allclose(first.values, second.values, rtol=1e-6, atol=1e-7)
