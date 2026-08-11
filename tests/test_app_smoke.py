import os

import numpy as np
import pygame
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from ant_foraging.app import AntForagingApp
from ant_foraging.config import SimulationConfig
from ant_foraging.renderer import PheromoneLayer
from ant_foraging.ui import ControlAction, find_ui_font_path


def test_pygame_app_starts_draws_and_exits() -> None:
    config = SimulationConfig(
        world_width=400,
        world_height=240,
        panel_width=240,
        max_ants=20,
        spawn_rate=20,
    )
    app = AntForagingApp(config)
    assert app.run(max_frames=3) == 0
    assert len(app.simulation.ants) >= 1


def test_application_controls_change_state_deterministically() -> None:
    config = SimulationConfig(
        world_width=400,
        world_height=240,
        panel_width=240,
        max_ants=20,
        spawn_rate=20,
    )
    app = AntForagingApp(config)
    app._apply_action(ControlAction("pause"))
    assert app.paused
    app._apply_action(ControlAction("step"))
    app._advance(0.0)
    assert app.simulation.metrics.simulation_time == config.fixed_dt
    app._apply_action(ControlAction("layer", PheromoneLayer.FOOD))
    assert app.layer is PheromoneLayer.FOOD
    app._apply_action(ControlAction("speed", 4.0))
    assert app.speed == 4.0
    app._apply_action(ControlAction("debug"))
    assert app.debug
    app._apply_action(ControlAction("config", ("ant_speed", 75.0)))
    assert app.simulation.config.ant_speed == 75.0
    app._apply_action(ControlAction("scenario", "wall"))
    assert app.simulation.scenario_name == "wall"
    app.running = False
    app.run(max_frames=0)


def test_home_pheromone_layer_changes_world_pixels() -> None:
    config = SimulationConfig(
        world_width=400,
        world_height=240,
        panel_width=240,
        max_ants=1,
        spawn_rate=0,
    )
    app = AntForagingApp(config)
    app.layer = PheromoneLayer.HOME
    app.simulation.home_field.deposit(200.0, 120.0, 100.0)
    app.simulation.home_field.update(config.field_dt, 0.0, 0.0)
    app.draw()
    pixels = pygame.surfarray.array3d(app.screen)
    patch = pixels[190:210, 110:130].astype(np.float32)
    assert patch[..., 2].mean() > patch[..., 0].mean()
    app.running = False
    app.run(max_frames=0)


def test_ui_font_can_render_distinct_chinese_glyphs() -> None:
    pygame.font.init()
    font = pygame.font.Font(find_ui_font_path(), 20)
    first = pygame.surfarray.array_alpha(font.render("蚁", True, (255, 255, 255)))
    second = pygame.surfarray.array_alpha(font.render("群", True, (255, 255, 255)))
    assert first.max() > 0 and second.max() > 0
    if first.shape == second.shape and np.array_equal(first, second):
        pytest.skip("system font fallback has no distinct CJK glyphs")


def post_and_process(app: AntForagingApp, event: pygame.event.Event) -> None:
    pygame.event.post(event)
    app.process_events()


def test_dragging_nest_pauses_commits_and_restores_running_state() -> None:
    config = SimulationConfig(
        world_width=400,
        world_height=240,
        panel_width=240,
        max_ants=1,
        spawn_rate=0,
    )
    app = AntForagingApp(config)
    start = (round(app.simulation.nest.x), round(app.simulation.nest.y))
    target = (80, 60)

    post_and_process(
        app,
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=start),
    )
    assert app.drag_state is not None
    assert app.paused
    before_time = app.simulation.metrics.simulation_time
    app._advance(1.0)
    assert app.simulation.metrics.simulation_time == before_time
    post_and_process(
        app,
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE, mod=0, unicode=" "),
    )
    assert app.paused
    app._advance(1.0)
    assert app.simulation.metrics.simulation_time == before_time

    post_and_process(
        app, pygame.event.Event(pygame.MOUSEMOTION, pos=target, rel=(0, 0), buttons=(1, 0, 0))
    )
    assert app.drag_state is not None and app.drag_state.placement.valid
    post_and_process(app, pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=target))

    assert app.drag_state is None
    assert not app.paused
    assert app.simulation.entity_anchor(app.selected_entity) == (80.0, 60.0)
    app.running = False
    app.run(max_frames=0)


def test_invalid_drag_is_rejected_and_escape_cancels_without_exiting() -> None:
    config = SimulationConfig(
        world_width=400,
        world_height=240,
        panel_width=240,
        max_ants=1,
        spawn_rate=0,
    )
    app = AntForagingApp(config)
    original = (app.simulation.nest.x, app.simulation.nest.y)
    start = (round(original[0]), round(original[1]))

    post_and_process(
        app,
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=start),
    )
    post_and_process(
        app,
        pygame.event.Event(pygame.MOUSEMOTION, pos=(0, 0), rel=(0, 0), buttons=(1, 0, 0)),
    )
    assert app.drag_state is not None and not app.drag_state.placement.valid
    app.draw()
    post_and_process(app, pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(0, 0)))
    assert (app.simulation.nest.x, app.simulation.nest.y) == original
    assert "边界" in app.message

    post_and_process(
        app,
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=start),
    )
    assert app.drag_state is not None
    post_and_process(
        app,
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, mod=0, unicode=""),
    )
    assert app.drag_state is None
    assert app.running
    assert (app.simulation.nest.x, app.simulation.nest.y) == original
    app.running = False
    app.run(max_frames=0)


def test_dragging_while_already_paused_keeps_application_paused() -> None:
    config = SimulationConfig(
        world_width=400,
        world_height=240,
        panel_width=240,
        max_ants=1,
        spawn_rate=0,
    )
    app = AntForagingApp(config)
    app.paused = True
    food = app.simulation.food_sources[0]
    start = (round(food.x), round(food.y))
    target = (320, 60)

    post_and_process(
        app,
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=start),
    )
    post_and_process(app, pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=target))
    assert app.paused
    assert (food.x, food.y) == (320.0, 60.0)
    app.running = False
    app.run(max_frames=0)


def test_reset_keeps_edited_layout_and_restore_action_returns_to_preset() -> None:
    config = SimulationConfig(
        world_width=400,
        world_height=240,
        panel_width=240,
        max_ants=1,
        spawn_rate=0,
    )
    app = AntForagingApp(config)
    original = app.simulation.entity_anchor(
        app.simulation.entity_at(app.simulation.nest.x, app.simulation.nest.y)
    )
    app.simulation.move_entity(app.simulation.entity_at(*original), 80.0, 60.0)

    app._apply_action(ControlAction("reset"))
    assert (app.simulation.nest.x, app.simulation.nest.y) == (80.0, 60.0)
    app._apply_action(ControlAction("restore_preset"))
    assert (app.simulation.nest.x, app.simulation.nest.y) == original
    app.running = False
    app.run(max_frames=0)


def test_dragging_rectangular_obstacle_commits_new_collision_map() -> None:
    config = SimulationConfig(
        world_width=400,
        world_height=240,
        panel_width=240,
        max_ants=1,
        spawn_rate=0,
    )
    app = AntForagingApp(config, "wall")
    obstacle = app.simulation.obstacles[0]
    old_center = (obstacle.x + obstacle.width / 2, obstacle.y + obstacle.height / 2)
    mouse_down = (round(obstacle.x + 5), round(obstacle.y + 5))
    mouse_target = (235, 25)

    post_and_process(
        app,
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=mouse_down),
    )
    post_and_process(
        app,
        pygame.event.Event(
            pygame.MOUSEMOTION,
            pos=mouse_target,
            rel=(0, 0),
            buttons=(1, 0, 0),
        ),
    )
    assert app.drag_state is not None and app.drag_state.placement.valid
    post_and_process(
        app,
        pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=mouse_target),
    )

    moved = app.simulation.obstacles[0]
    new_center = (moved.x + moved.width / 2, moved.y + moved.height / 2)
    assert (round(moved.x, 1), round(moved.y, 1)) == (230.0, 20.4)
    assert app.simulation.collision.is_position_free(*old_center)
    assert not app.simulation.collision.is_position_free(*new_center)
    app.running = False
    app.run(max_frames=0)


def test_clicking_ant_still_selects_when_no_editable_entity_is_hit() -> None:
    config = SimulationConfig(
        world_width=400,
        world_height=240,
        panel_width=240,
        max_ants=1,
        spawn_rate=0,
    )
    app = AntForagingApp(config)
    ant = app.simulation.add_ant(200.0, 30.0, 0.0)
    post_and_process(
        app,
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(200, 30)),
    )
    assert app.selected_ant_id == ant.id
    assert app.selected_entity is None
    assert app.drag_state is None
    app.running = False
    app.run(max_frames=0)


def test_restore_preset_button_discards_layout_edits() -> None:
    config = SimulationConfig(
        world_width=400,
        world_height=240,
        panel_width=240,
        max_ants=1,
        spawn_rate=0,
    )
    app = AntForagingApp(config)
    original = (app.simulation.nest.x, app.simulation.nest.y)
    app.simulation.move_entity(app.simulation.entity_at(*original), 80.0, 60.0)
    restore_button = next(
        button for button in app.panel.buttons if button.action.kind == "restore_preset"
    )
    post_and_process(
        app,
        pygame.event.Event(
            pygame.MOUSEBUTTONDOWN,
            button=1,
            pos=restore_button.rect.center,
        ),
    )
    assert (app.simulation.nest.x, app.simulation.nest.y) == original
    app.running = False
    app.run(max_frames=0)


def test_drag_preview_uses_green_for_valid_and_red_for_invalid_positions() -> None:
    config = SimulationConfig(
        world_width=400,
        world_height=240,
        panel_width=240,
        max_ants=1,
        spawn_rate=0,
    )
    app = AntForagingApp(config)
    start = (round(app.simulation.nest.x), round(app.simulation.nest.y))
    post_and_process(
        app,
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=start),
    )

    app._update_drag(80.0, 60.0)
    assert app.drag_state is not None and app.drag_state.placement.valid
    app.draw()
    valid_pixels = pygame.surfarray.array3d(app.screen)[50:111, 30:91].astype(np.int16)
    assert np.max(valid_pixels[..., 1] - valid_pixels[..., 0]) > 80

    app._update_drag(20.0, 60.0)
    assert app.drag_state is not None and not app.drag_state.placement.valid
    app.draw()
    invalid_pixels = pygame.surfarray.array3d(app.screen)[0:50, 30:91].astype(np.int16)
    assert np.max(invalid_pixels[..., 0] - invalid_pixels[..., 1]) > 80

    app._cancel_drag(show_message=False)
    app.running = False
    app.run(max_frames=0)
