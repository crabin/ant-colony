"""Pygame renderer for the simulation world."""

from __future__ import annotations

import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import math
from enum import StrEnum

import numpy as np
import pygame

from .config import SimulationConfig
from .editing import DragPreview, EditableEntityRef
from .entities import AntState, CircleObstacle, RectObstacle
from .simulation import Simulation


class PheromoneLayer(StrEnum):
    NONE = "none"
    HOME = "home"
    FOOD = "food"
    BOTH = "both"

    def next(self) -> PheromoneLayer:
        sequence = tuple(type(self))
        return sequence[(sequence.index(self) + 1) % len(sequence)]


class Renderer:
    """Draws only; it never advances or randomizes simulation state."""

    BACKGROUND = (22, 25, 31)
    GRID = (31, 35, 43)
    WALL = (82, 88, 101)
    NEST = (133, 94, 66)
    NEST_RING = (214, 164, 110)
    FOOD = (117, 207, 95)
    SEARCHING = (228, 231, 238)
    RETURNING = (255, 178, 72)
    SELECTED = (255, 241, 118)
    VALID_PLACEMENT = (80, 225, 135)
    INVALID_PLACEMENT = (235, 82, 82)
    HOME_COLOR = np.array([30.0, 170.0, 245.0], dtype=np.float32)
    FOOD_COLOR = np.array([245.0, 88.0, 42.0], dtype=np.float32)

    def __init__(self, screen: pygame.Surface, config: SimulationConfig) -> None:
        self.screen = screen
        self.config = config
        self.world_rect = pygame.Rect(0, 0, config.world_width, config.world_height)
        self._heatmap: pygame.Surface | None = None
        self._heatmap_key: tuple[int, int, PheromoneLayer] | None = None

    def _normalized(self, values: np.ndarray, max_value: float) -> np.ndarray:
        scaled = np.log1p(values) / math.log1p(max_value)
        return np.power(np.clip(scaled, 0.0, 1.0), 0.62, dtype=np.float32)

    def _build_heatmap(
        self,
        simulation: Simulation,
        layer: PheromoneLayer,
    ) -> pygame.Surface | None:
        if layer is PheromoneLayer.NONE:
            return None
        key = (simulation.home_field.revision, simulation.food_field.revision, layer)
        if self._heatmap is not None and self._heatmap_key == key:
            return self._heatmap

        shape = (*simulation.home_field.values.shape, 3)
        rgb = np.zeros(shape, dtype=np.float32)
        alpha = np.zeros(simulation.home_field.values.shape, dtype=np.float32)
        if layer in (PheromoneLayer.HOME, PheromoneLayer.BOTH):
            home = self._normalized(simulation.home_field.values, simulation.config.pheromone_max)
            rgb += home[..., None] * self.HOME_COLOR
            alpha = np.maximum(alpha, home)
        if layer in (PheromoneLayer.FOOD, PheromoneLayer.BOTH):
            food = self._normalized(simulation.food_field.values, simulation.config.pheromone_max)
            rgb += food[..., None] * self.FOOD_COLOR
            alpha = np.maximum(alpha, food)
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        surface = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
        surface = pygame.transform.smoothscale(surface, self.world_rect.size)
        surface.set_alpha(155)
        self._heatmap = surface
        self._heatmap_key = key
        return surface

    def _draw_grid(self) -> None:
        step = 80
        for x in range(0, self.config.world_width, step):
            pygame.draw.line(self.screen, self.GRID, (x, 0), (x, self.config.world_height))
        for y in range(0, self.config.world_height, step):
            pygame.draw.line(self.screen, self.GRID, (0, y), (self.config.world_width, y))

    def _draw_obstacles(self, simulation: Simulation) -> None:
        for obstacle in simulation.obstacles:
            if isinstance(obstacle, RectObstacle):
                pygame.draw.rect(
                    self.screen,
                    self.WALL,
                    pygame.Rect(obstacle.x, obstacle.y, obstacle.width, obstacle.height),
                    border_radius=3,
                )
            elif isinstance(obstacle, CircleObstacle):
                pygame.draw.circle(
                    self.screen,
                    self.WALL,
                    (round(obstacle.x), round(obstacle.y)),
                    round(obstacle.radius),
                )

    def _draw_food(self, simulation: Simulation) -> None:
        for food in simulation.food_sources:
            fraction = food.remaining / max(food.initial_amount, 1)
            radius = max(5, round(food.radius * math.sqrt(fraction))) if food.remaining else 4
            center = (round(food.x), round(food.y))
            pygame.draw.circle(self.screen, self.FOOD, center, radius)
            pygame.draw.circle(self.screen, (193, 242, 149), center, round(food.radius), 1)

    def _draw_nest(self, simulation: Simulation) -> None:
        center = (round(simulation.nest.x), round(simulation.nest.y))
        pygame.draw.circle(self.screen, self.NEST, center, round(simulation.nest.radius))
        pygame.draw.circle(
            self.screen,
            self.NEST_RING,
            center,
            round(simulation.nest.radius + 4),
            2,
        )

    def _draw_ants(self, simulation: Simulation, selected_ant_id: int | None) -> None:
        for ant in simulation.ants:
            color = self.RETURNING if ant.state is AntState.RETURNING else self.SEARCHING
            if ant.id == selected_ant_id:
                color = self.SELECTED
            start = (round(ant.x), round(ant.y))
            length = 5 if ant.id == selected_ant_id else 3
            end = (
                round(ant.x - math.cos(ant.heading) * length),
                round(ant.y - math.sin(ant.heading) * length),
            )
            pygame.draw.line(self.screen, color, start, end, 2)
            if ant.carrying_food:
                pygame.draw.circle(self.screen, self.FOOD, start, 2)

    def _draw_entity_shape(
        self,
        entity: object,
        x: float,
        y: float,
        color: tuple[int, int, int] | tuple[int, int, int, int],
        *,
        width: int = 0,
        surface: pygame.Surface | None = None,
    ) -> None:
        target = surface or self.screen
        if isinstance(entity, RectObstacle):
            pygame.draw.rect(
                target,
                color,
                pygame.Rect(round(x), round(y), round(entity.width), round(entity.height)),
                width,
                border_radius=3,
            )
        else:
            radius = round(entity.radius)
            pygame.draw.circle(target, color, (round(x), round(y)), radius, width)

    def _draw_entity_selection(
        self, simulation: Simulation, selected_entity: EditableEntityRef | None
    ) -> None:
        if selected_entity is None:
            return
        try:
            entity = simulation.get_entity(selected_entity)
        except ValueError:
            return
        self._draw_entity_shape(
            entity,
            float(entity.x),
            float(entity.y),
            self.SELECTED,
            width=3,
        )

    def _draw_drag_preview(self, simulation: Simulation, preview: DragPreview | None) -> None:
        if preview is None:
            return
        try:
            entity = simulation.get_entity(preview.entity)
        except ValueError:
            return
        color = self.VALID_PLACEMENT if preview.placement.valid else self.INVALID_PLACEMENT
        overlay = pygame.Surface(self.world_rect.size, pygame.SRCALPHA)
        self._draw_entity_shape(
            entity,
            preview.x,
            preview.y,
            (*color, 55),
            surface=overlay,
        )
        self._draw_entity_shape(
            entity,
            preview.x,
            preview.y,
            (*color, 235),
            width=3,
            surface=overlay,
        )
        self.screen.blit(overlay, self.world_rect.topleft)

    def _draw_debug(self, simulation: Simulation, selected_ant_id: int | None) -> None:
        if selected_ant_id is None:
            return
        ant = next((item for item in simulation.ants if item.id == selected_ant_id), None)
        decision = simulation.last_decisions.get(selected_ant_id)
        if ant is None or decision is None:
            return
        origin = (round(ant.x), round(ant.y))
        for probe in decision.probes:
            color = (220, 70, 70) if probe.blocked else (90, 220, 200)
            target = (round(probe.x), round(probe.y))
            pygame.draw.line(self.screen, color, origin, target, 1)
            pygame.draw.circle(self.screen, color, target, 3)
        desired = (
            round(ant.x + math.cos(decision.desired_heading) * 20),
            round(ant.y + math.sin(decision.desired_heading) * 20),
        )
        pygame.draw.line(self.screen, self.SELECTED, origin, desired, 2)

    def draw_world(
        self,
        simulation: Simulation,
        layer: PheromoneLayer,
        *,
        debug: bool = False,
        selected_ant_id: int | None = None,
        selected_entity: EditableEntityRef | None = None,
        drag_preview: DragPreview | None = None,
    ) -> None:
        self.screen.set_clip(self.world_rect)
        self.screen.fill(self.BACKGROUND, self.world_rect)
        self._draw_grid()
        heatmap = self._build_heatmap(simulation, layer)
        if heatmap is not None:
            self.screen.blit(heatmap, (0, 0))
        self._draw_obstacles(simulation)
        self._draw_food(simulation)
        self._draw_nest(simulation)
        self._draw_entity_selection(simulation, selected_entity)
        self._draw_drag_preview(simulation, drag_preview)
        self._draw_ants(simulation, selected_ant_id)
        if debug:
            self._draw_debug(simulation, selected_ant_id)
        self.screen.set_clip(None)
