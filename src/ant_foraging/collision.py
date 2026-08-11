"""Static obstacle rasterization and conservative movement checks."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

from .entities import Obstacle


class CollisionMap:
    """A low-resolution occupancy map shared by agents and pheromone fields."""

    def __init__(
        self,
        world_width: int,
        world_height: int,
        cell_size: int,
        obstacles: Iterable[Obstacle] = (),
    ) -> None:
        self.world_width = world_width
        self.world_height = world_height
        self.cell_size = cell_size
        self.width_cells = math.ceil(world_width / cell_size)
        self.height_cells = math.ceil(world_height / cell_size)
        self.blocked: NDArray[np.bool_] = np.zeros(
            (self.height_cells, self.width_cells), dtype=np.bool_
        )
        self.obstacles = tuple(obstacles)
        for obstacle in self.obstacles:
            self.blocked |= obstacle.rasterize(
                self.width_cells,
                self.height_cells,
                self.cell_size,
            )

    def is_position_free(self, x: float, y: float, radius: float = 0.0) -> bool:
        if x - radius < 0.0 or y - radius < 0.0:
            return False
        if x + radius >= self.world_width or y + radius >= self.world_height:
            return False
        return all(not obstacle.contains(x, y, radius) for obstacle in self.obstacles)

    def is_probe_free(self, x: float, y: float) -> bool:
        if not (0.0 <= x < self.world_width and 0.0 <= y < self.world_height):
            return False
        col = min(int(x / self.cell_size), self.width_cells - 1)
        row = min(int(y / self.cell_size), self.height_cells - 1)
        return not bool(self.blocked[row, col])
