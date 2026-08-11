import numpy as np
import pytest

from ant_foraging import Simulation, SimulationConfig
from ant_foraging.editing import EditableEntityRef
from ant_foraging.entities import RectObstacle


def make_config(seed: int = 7) -> SimulationConfig:
    return SimulationConfig(
        world_width=400,
        world_height=240,
        panel_width=200,
        max_ants=20,
        spawn_rate=0,
        seed=seed,
    )


def test_move_nest_preserves_runtime_counters_and_reset_preserves_layout() -> None:
    simulation = Simulation(make_config(), "open")
    simulation.nest.delivered_food = 3
    simulation.nest.spawn_credit = 0.75
    simulation.move_entity(EditableEntityRef.nest(), 80.0, 60.0)

    assert simulation.entity_anchor(EditableEntityRef.nest()) == (80.0, 60.0)
    assert simulation.nest.delivered_food == 3
    assert simulation.nest.spawn_credit == 0.75

    simulation.reset()
    assert simulation.entity_anchor(EditableEntityRef.nest()) == (80.0, 60.0)
    assert simulation.nest.delivered_food == 0
    assert simulation.nest.spawn_credit == 0.0


def test_restore_preset_discards_layout_edits() -> None:
    simulation = Simulation(make_config(), "open")
    original = simulation.entity_anchor(EditableEntityRef.nest())
    simulation.move_entity(EditableEntityRef.nest(), 80.0, 60.0)
    simulation.restore_preset()
    assert simulation.entity_anchor(EditableEntityRef.nest()) == original


def test_move_food_preserves_inventory_and_changes_interaction_location() -> None:
    simulation = Simulation(make_config(), "open")
    food = simulation.food_sources[0]
    food.remaining = 123
    old_position = (food.x, food.y)

    simulation.move_entity(EditableEntityRef.food(food.id), 320.0, 60.0)

    assert (food.x, food.y) == (320.0, 60.0)
    assert food.remaining == 123
    assert not food.contains(*old_position)
    assert food.contains(320.0, 60.0)


def test_invalid_move_is_rejected_without_partial_mutation() -> None:
    simulation = Simulation(make_config(), "wall")
    ref = EditableEntityRef.obstacle(1)
    obstacle = simulation.get_entity(ref)
    before_anchor = simulation.entity_anchor(ref)
    before_blocked = simulation.collision.blocked.copy()
    before_home = simulation.home_field.values.copy()

    with pytest.raises(ValueError, match="蚁穴"):
        simulation.move_entity(ref, 30.0, 70.0)

    assert simulation.get_entity(ref) is obstacle
    assert simulation.entity_anchor(ref) == before_anchor
    assert np.array_equal(simulation.collision.blocked, before_blocked)
    assert np.array_equal(simulation.home_field.values, before_home)


def test_moving_obstacle_rebuilds_collision_and_field_masks_without_global_clear() -> None:
    simulation = Simulation(make_config(), "wall")
    ref = EditableEntityRef.obstacle(1)
    obstacle = simulation.get_entity(ref)
    assert isinstance(obstacle, RectObstacle)
    old_anchor = (obstacle.x, obstacle.y)
    old_center = (obstacle.x + obstacle.width / 2, obstacle.y + obstacle.height / 2)
    unaffected = (100.0, 30.0)

    simulation.home_field.values.fill(4.0)
    simulation.food_field.values.fill(6.0)
    simulation.home_field.values[simulation.home_field.blocked] = 0.0
    simulation.food_field.values[simulation.food_field.blocked] = 0.0
    old_revision = simulation.home_field.revision

    simulation.move_entity(ref, 230.0, 20.0)
    moved = simulation.get_entity(ref)
    assert isinstance(moved, RectObstacle)
    new_center = (moved.x + moved.width / 2, moved.y + moved.height / 2)

    assert simulation.collision.is_position_free(*old_center)
    assert not simulation.collision.is_position_free(*new_center)
    assert simulation.home_field.sample(*new_center) == 0.0
    assert simulation.food_field.sample(*new_center) == 0.0
    assert simulation.home_field.sample(*unaffected) > 0.0
    assert simulation.food_field.sample(*unaffected) > 0.0
    assert simulation.home_field.revision == old_revision + 1
    assert simulation.entity_anchor(ref) != old_anchor


def test_obstacle_cannot_be_moved_over_an_ant() -> None:
    simulation = Simulation(make_config(), "wall")
    simulation.add_ant(120.0, 40.0, 0.0)
    placement = simulation.validate_entity_position(
        EditableEntityRef.obstacle(1),
        110.0,
        20.0,
    )
    assert not placement.valid
    assert "蚂蚁" in placement.reason


def test_entity_hit_testing_prioritizes_nest_food_then_obstacle() -> None:
    simulation = Simulation(make_config(), "wall")
    assert simulation.entity_at(simulation.nest.x, simulation.nest.y) == EditableEntityRef.nest()
    food = simulation.food_sources[0]
    assert simulation.entity_at(food.x, food.y) == EditableEntityRef.food(food.id)
    obstacle = simulation.obstacles[0]
    assert simulation.entity_at(obstacle.x + 1.0, obstacle.y + 1.0) == EditableEntityRef.obstacle(
        obstacle.id
    )


def test_layout_geometry_participates_in_state_digest() -> None:
    first = Simulation(make_config(11), "open")
    second = Simulation(make_config(11), "open")
    second.move_entity(EditableEntityRef.food(1), 320.0, 60.0)
    assert first.state_digest() != second.state_digest()


def test_moved_food_and_nest_are_used_by_pickup_and_delivery() -> None:
    simulation = Simulation(make_config(), "open")
    food_ref = EditableEntityRef.food(1)
    nest_ref = EditableEntityRef.nest()
    simulation.move_entity(food_ref, 300.0, 60.0)
    ant = simulation.add_ant(300.0, 60.0, 0.0)

    simulation.step()
    assert ant.carrying_food
    assert simulation.food_sources[0].remaining == simulation.food_sources[0].initial_amount - 1

    simulation.move_entity(nest_ref, 80.0, 60.0)
    ant.x, ant.y = 80.0, 60.0
    simulation.step()
    assert not ant.carrying_food
    assert simulation.nest.delivered_food == 1
    simulation.assert_invariants()


def test_same_edit_sequence_and_seed_remain_deterministic() -> None:
    first = Simulation(make_config(31), "wall")
    second = Simulation(make_config(31), "wall")
    edits = [
        (EditableEntityRef.nest(), 70.0, 55.0),
        (EditableEntityRef.food(1), 330.0, 55.0),
        (EditableEntityRef.obstacle(1), 220.0, 20.0),
    ]
    for ref, x, y in edits:
        first.move_entity(ref, x, y)
        second.move_entity(ref, x, y)
    first.run_steps(300)
    second.run_steps(300)
    assert first.state_digest() == second.state_digest()
    first.assert_invariants()
    second.assert_invariants()


def test_edited_layout_replays_after_reset_with_same_seed() -> None:
    simulation = Simulation(make_config(41), "wall")
    simulation.move_entity(EditableEntityRef.food(1), 330.0, 55.0)
    simulation.move_entity(EditableEntityRef.obstacle(1), 220.0, 20.0)
    simulation.run_steps(240)
    expected = simulation.state_digest()

    simulation.reset()
    simulation.run_steps(240)
    assert simulation.state_digest() == expected


def test_moving_circle_obstacle_updates_geometry_and_collision() -> None:
    simulation = Simulation(make_config(), "double")
    ref = EditableEntityRef.obstacle(2)
    circle = simulation.get_entity(ref)
    old_center = (circle.x, circle.y)

    simulation.move_entity(ref, 340.0, 200.0)

    moved = simulation.get_entity(ref)
    assert (moved.x, moved.y) == (340.0, 200.0)
    assert simulation.collision.is_position_free(*old_center)
    assert not simulation.collision.is_position_free(340.0, 200.0)
