from dataclasses import fields

import pytest

from ant_foraging.config import SimulationConfig


def test_default_config_is_valid_and_copy_is_independent() -> None:
    config = SimulationConfig()
    copied = config.copy(seed=99)
    assert copied.seed == 99
    assert config.seed == 1
    assert copied.collision_retry_degrees == config.collision_retry_degrees
    assert {field.name for field in fields(config)} >= {"fixed_dt", "cell_size", "seed"}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("world_width", 100),
        ("fixed_dt", 1.0),
        ("field_update_hz", 0.0),
        ("cell_size", 0),
        ("ant_speed", -1.0),
        ("diffusion_rate", -1.0),
        ("evaporation_rate", -1.0),
        ("seed", -1),
    ],
)
def test_invalid_config_is_rejected(field: str, value: int | float) -> None:
    with pytest.raises(ValueError):
        SimulationConfig(**{field: value})


def test_json_configuration_round_trip_and_unknown_key_rejection(tmp_path) -> None:
    path = tmp_path / "config.json"
    original = SimulationConfig(seed=42, max_ants=123)
    original.save_json(path)
    loaded = SimulationConfig.load_json(path)
    assert loaded == original
    with pytest.raises(ValueError, match="unknown configuration fields"):
        SimulationConfig.from_dict({"max_antts": 100})
