"""Interactive Pygame application and fixed-step loop."""

from __future__ import annotations

import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import secrets
from dataclasses import dataclass

import pygame

from .config import SimulationConfig
from .editing import DragPreview, EditableEntityRef, PlacementResult
from .renderer import PheromoneLayer, Renderer
from .simulation import Simulation
from .ui import ControlAction, ControlPanel


@dataclass(slots=True)
class DragState:
    entity: EditableEntityRef
    offset_x: float
    offset_y: float
    x: float
    y: float
    placement: PlacementResult
    paused_before_drag: bool

    @property
    def preview(self) -> DragPreview:
        return DragPreview(self.entity, self.x, self.y, self.placement)


class AntForagingApp:
    def __init__(
        self,
        config: SimulationConfig | None = None,
        scenario: str = "open",
    ) -> None:
        pygame.init()
        self.config = config or SimulationConfig()
        self.screen = pygame.display.set_mode(self.config.window_size)
        pygame.display.set_caption("Ant Colony Foraging / 蚁群觅食")
        self.clock = pygame.time.Clock()
        self.simulation = Simulation(self.config, scenario)
        self.renderer = Renderer(self.screen, self.simulation.config)
        self.panel = ControlPanel(
            self.config.panel_width,
            self.config.world_width,
            self.config.world_height,
            self.config.seed,
        )
        self.running = True
        self.paused = False
        self.single_step_requested = False
        self.speed = 1.0
        self.layer = PheromoneLayer.BOTH
        self.debug = False
        self.selected_ant_id: int | None = None
        self.selected_entity: EditableEntityRef | None = None
        self.drag_state: DragState | None = None
        self.accumulator = 0.0
        self.message = ""
        self._message_frames = 0

    def _show_message(self, text: str, frames: int = 180) -> None:
        self.message = text
        self._message_frames = frames

    def _reset(
        self,
        *,
        seed: int | None = None,
        scenario: str | None = None,
        restore_preset: bool = False,
    ) -> None:
        self.drag_state = None
        self.simulation.reset(
            seed=seed,
            scenario=scenario,
            restore_preset=restore_preset,
        )
        self.accumulator = 0.0
        self.selected_ant_id = None
        self.selected_entity = None
        self.panel.sync_seed(self.simulation.config.seed)

    def _apply_action(self, action: ControlAction) -> None:
        try:
            if action.kind == "pause":
                self.paused = not self.paused
            elif action.kind == "step":
                self.paused = True
                self.single_step_requested = True
            elif action.kind == "reset":
                self._reset()
            elif action.kind == "new_seed":
                self._reset(seed=secrets.randbits(32))
            elif action.kind == "restore_preset":
                self._reset(restore_preset=True)
            elif action.kind == "seed":
                self._reset(seed=int(action.value))
            elif action.kind == "scenario":
                self._reset(scenario=str(action.value))
            elif action.kind == "layer":
                self.layer = PheromoneLayer(action.value)
            elif action.kind == "speed":
                self.speed = float(action.value)
            elif action.kind == "debug":
                self.debug = not self.debug
            elif action.kind == "config":
                name, value = action.value
                self.simulation.update_config(**{name: value})
        except (TypeError, ValueError) as exc:
            self._show_message(str(exc))

    def _begin_drag(self, entity: EditableEntityRef, mouse_x: float, mouse_y: float) -> None:
        x, y = self.simulation.entity_anchor(entity)
        self.drag_state = DragState(
            entity=entity,
            offset_x=x - mouse_x,
            offset_y=y - mouse_y,
            x=x,
            y=y,
            placement=PlacementResult(True),
            paused_before_drag=self.paused,
        )
        self.paused = True
        self.selected_entity = entity
        self.selected_ant_id = None

    def _update_drag(self, mouse_x: float, mouse_y: float) -> None:
        if self.drag_state is None:
            return
        x = float(mouse_x) + self.drag_state.offset_x
        y = float(mouse_y) + self.drag_state.offset_y
        self.drag_state.x = x
        self.drag_state.y = y
        self.drag_state.placement = self.simulation.validate_entity_position(
            self.drag_state.entity, x, y
        )

    def _finish_drag(self) -> None:
        if self.drag_state is None:
            return
        drag = self.drag_state
        if drag.placement.valid:
            try:
                self.simulation.move_entity(drag.entity, drag.x, drag.y)
            except ValueError as exc:
                self._show_message(str(exc))
            else:
                label = self.simulation.entity_label(drag.entity)
                self._show_message(f"已移动{label}；旧信息素会自然蒸发")
        else:
            self._show_message(drag.placement.reason)
        self.drag_state = None
        self.paused = drag.paused_before_drag
        self.accumulator = 0.0

    def _cancel_drag(self, *, show_message: bool = True) -> None:
        if self.drag_state is None:
            return
        paused_before_drag = self.drag_state.paused_before_drag
        self.drag_state = None
        self.paused = paused_before_drag
        self.accumulator = 0.0
        if show_message:
            self._show_message("已取消移动")

    def _handle_key(self, event: pygame.event.Event) -> None:
        if event.key == pygame.K_ESCAPE:
            if self.drag_state is not None:
                self._cancel_drag()
            else:
                self.running = False
        elif event.key == pygame.K_SPACE:
            self._apply_action(ControlAction("pause"))
        elif event.key == pygame.K_n:
            self._apply_action(ControlAction("step"))
        elif event.key == pygame.K_r:
            if event.mod & pygame.KMOD_CTRL:
                self._apply_action(ControlAction("restore_preset"))
            else:
                kind = "new_seed" if event.mod & pygame.KMOD_SHIFT else "reset"
                self._apply_action(ControlAction(kind))
        elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
            self.speed = {
                pygame.K_1: 0.25,
                pygame.K_2: 1.0,
                pygame.K_3: 2.0,
                pygame.K_4: 4.0,
            }[event.key]
        elif event.key == pygame.K_p:
            self.layer = self.layer.next()
        elif event.key == pygame.K_d:
            self.debug = not self.debug
        elif event.key in (pygame.K_F1, pygame.K_F2, pygame.K_F3):
            scenario = {
                pygame.K_F1: "open",
                pygame.K_F2: "wall",
                pygame.K_F3: "double",
            }[event.key]
            self._reset(scenario=scenario)

    def process_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                continue
            if event.type == pygame.KEYDOWN and self.drag_state is not None:
                if event.key == pygame.K_ESCAPE:
                    self._cancel_drag()
                continue
            if event.type == pygame.KEYDOWN and not self.panel.seed_input.active:
                self._handle_key(event)
                continue
            if self.drag_state is not None:
                if event.type == pygame.MOUSEMOTION:
                    self._update_drag(*event.pos)
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    self._update_drag(*event.pos)
                    self._finish_drag()
                continue
            for action in self.panel.handle_event(event):
                self._apply_action(action)
            if (
                event.type == pygame.MOUSEBUTTONDOWN
                and event.button == 1
                and event.pos[0] < self.config.world_width
            ):
                entity = self.simulation.entity_at(*event.pos)
                if entity is not None:
                    self._begin_drag(entity, *event.pos)
                    continue
                ant = self.simulation.nearest_ant(*event.pos)
                self.selected_ant_id = ant.id if ant is not None else None
                self.selected_entity = None

    def _advance(self, frame_dt: float) -> None:
        if self.drag_state is not None:
            return
        if self.single_step_requested:
            self.simulation.step(self.config.fixed_dt)
            self.single_step_requested = False
            return
        if self.paused:
            return
        self.accumulator += min(frame_dt, self.config.max_frame_dt) * self.speed
        catchup_steps = 0
        while (
            self.accumulator + 1.0e-12 >= self.config.fixed_dt
            and catchup_steps < self.config.max_catchup_steps
        ):
            self.simulation.step(self.config.fixed_dt)
            self.accumulator -= self.config.fixed_dt
            catchup_steps += 1
        if catchup_steps >= self.config.max_catchup_steps:
            self.accumulator = min(self.accumulator, self.config.fixed_dt)

    def draw(self) -> None:
        self.renderer.draw_world(
            self.simulation,
            self.layer,
            debug=self.debug,
            selected_ant_id=self.selected_ant_id,
            selected_entity=self.selected_entity,
            drag_preview=self.drag_state.preview if self.drag_state is not None else None,
        )
        self.panel.draw(
            self.screen,
            self.simulation,
            paused=self.paused,
            speed=self.speed,
            layer=self.layer,
            fps=self.clock.get_fps(),
            debug=self.debug,
            selected_ant_id=self.selected_ant_id,
            selected_entity=self.selected_entity,
            message=self.message if self._message_frames > 0 else "",
        )
        pygame.display.flip()
        if self._message_frames > 0:
            self._message_frames -= 1

    def run(self, *, max_frames: int | None = None) -> int:
        frames = 0
        try:
            while self.running and (max_frames is None or frames < max_frames):
                frame_dt = self.clock.tick(self.config.render_fps) / 1000.0
                self.process_events()
                self._advance(frame_dt)
                self.draw()
                frames += 1
        finally:
            pygame.quit()
        return 0


def run_app(config: SimulationConfig | None = None, scenario: str = "open") -> int:
    return AntForagingApp(config, scenario).run()
