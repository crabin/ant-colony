"""Domain entities used by the simulation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class AntState(StrEnum):
    SEARCHING = "searching"
    RETURNING = "returning"


@dataclass(slots=True)
class Ant:
    id: int
    x: float
    y: float
    heading: float
    state: AntState = AntState.SEARCHING
    carrying_food: bool = False
    home_budget: float = 1.0
    food_budget: float = 1.0
    age: float = 0.0
    state_age: float = 0.0
    stuck_ticks: int = 0
    escape_ticks: int = 0
    wander: float = 0.0
    previous_x: float | None = None
    previous_y: float | None = None
    distance_travelled: float = 0.0

    @property
    def position(self) -> tuple[float, float]:
        return self.x, self.y


@dataclass(slots=True)
class Nest:
    x: float
    y: float
    radius: float
    spawn_rate: float
    spawn_credit: float = 0.0
    delivered_food: int = 0

    def contains(self, x: float, y: float, extra_radius: float = 0.0) -> bool:
        return math.hypot(x - self.x, y - self.y) <= self.radius + extra_radius


@dataclass(slots=True)
class FoodSource:
    id: int
    x: float
    y: float
    radius: float
    initial_amount: int
    remaining: int | None = None

    def __post_init__(self) -> None:
        if self.initial_amount < 0:
            raise ValueError("initial food amount cannot be negative")
        if self.remaining is None:
            self.remaining = self.initial_amount
        if not 0 <= self.remaining <= self.initial_amount:
            raise ValueError("remaining food must be between zero and initial amount")

    def contains(self, x: float, y: float, extra_radius: float = 0.0) -> bool:
        return math.hypot(x - self.x, y - self.y) <= self.radius + extra_radius

    def take_one(self) -> bool:
        if self.remaining <= 0:
            return False
        self.remaining -= 1
        return True


class Obstacle(Protocol):
    id: int

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool: ...

    def rasterize(
        self,
        width_cells: int,
        height_cells: int,
        cell_size: int,
    ) -> NDArray[np.bool_]: ...


@dataclass(frozen=True, slots=True)
class RectObstacle:
    id: int
    x: float
    y: float
    width: float
    height: float

    def __post_init__(self) -> None:
        if self.width <= 0.0 or self.height <= 0.0:
            raise ValueError("rectangle dimensions must be positive")

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (
            self.x - margin <= x <= self.x + self.width + margin
            and self.y - margin <= y <= self.y + self.height + margin
        )

    def rasterize(
        self,
        width_cells: int,
        height_cells: int,
        cell_size: int,
    ) -> NDArray[np.bool_]:
        xs = (np.arange(width_cells, dtype=np.float32) + 0.5) * cell_size
        ys = (np.arange(height_cells, dtype=np.float32) + 0.5) * cell_size
        return (
            (ys[:, None] >= self.y)
            & (ys[:, None] <= self.y + self.height)
            & (xs[None, :] >= self.x)
            & (xs[None, :] <= self.x + self.width)
        )


@dataclass(frozen=True, slots=True)
class CircleObstacle:
    id: int
    x: float
    y: float
    radius: float

    def __post_init__(self) -> None:
        if self.radius <= 0.0:
            raise ValueError("circle radius must be positive")

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        return math.hypot(x - self.x, y - self.y) <= self.radius + margin

    def rasterize(
        self,
        width_cells: int,
        height_cells: int,
        cell_size: int,
    ) -> NDArray[np.bool_]:
        xs = (np.arange(width_cells, dtype=np.float32) + 0.5) * cell_size
        ys = (np.arange(height_cells, dtype=np.float32) + 0.5) * cell_size
        dx = xs[None, :] - self.x
        dy = ys[:, None] - self.y
        return dx * dx + dy * dy <= self.radius * self.radius
