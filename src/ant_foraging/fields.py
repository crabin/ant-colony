"""Pheromone field sampling, deposition, diffusion, and evaporation."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


class PheromoneField:
    """A non-wrapping scalar field with no-flux obstacle boundaries."""

    def __init__(
        self,
        world_width: int,
        world_height: int,
        cell_size: int,
        blocked: NDArray[np.bool_],
        *,
        max_value: float,
        cutoff: float,
    ) -> None:
        self.world_width = world_width
        self.world_height = world_height
        self.cell_size = cell_size
        self.width_cells = math.ceil(world_width / cell_size)
        self.height_cells = math.ceil(world_height / cell_size)
        expected = (self.height_cells, self.width_cells)
        if blocked.shape != expected:
            raise ValueError(f"blocked shape {blocked.shape} does not match {expected}")
        self.blocked = blocked.copy()
        self.values: NDArray[np.float32] = np.zeros(expected, dtype=np.float32)
        self.pending: NDArray[np.float32] = np.zeros(expected, dtype=np.float32)
        self.max_value = float(max_value)
        self.cutoff = float(cutoff)
        self.revision = 0

    def clear(self) -> None:
        self.values.fill(0.0)
        self.pending.fill(0.0)
        self.revision += 1

    def set_blocked(self, blocked: NDArray[np.bool_]) -> None:
        """Replace the obstacle mask while preserving pheromone in unaffected cells."""

        if blocked.shape != self.blocked.shape:
            raise ValueError(f"blocked shape {blocked.shape} does not match {self.blocked.shape}")
        self.blocked = blocked.copy()
        self.values[self.blocked] = 0.0
        self.pending[self.blocked] = 0.0
        self.revision += 1

    def sample(self, x: float, y: float) -> float:
        """Bilinearly sample world coordinates; blocked/outside samples are zero."""

        if not (0.0 <= x < self.world_width and 0.0 <= y < self.world_height):
            return 0.0
        gx = x / self.cell_size - 0.5
        gy = y / self.cell_size - 0.5
        x0 = math.floor(gx)
        y0 = math.floor(gy)
        tx = gx - x0
        ty = gy - y0
        total = 0.0
        weight_sum = 0.0
        for row, wy in ((y0, 1.0 - ty), (y0 + 1, ty)):
            if not 0 <= row < self.height_cells:
                continue
            for col, wx in ((x0, 1.0 - tx), (x0 + 1, tx)):
                if not 0 <= col < self.width_cells or self.blocked[row, col]:
                    continue
                weight = wx * wy
                total += float(self.values[row, col]) * weight
                weight_sum += weight
        return total / weight_sum if weight_sum > 0.0 else 0.0

    def deposit(self, x: float, y: float, amount: float) -> float:
        """Distribute a deposit across adjacent cells and return accepted amount."""

        if amount <= 0.0 or not (0.0 <= x < self.world_width and 0.0 <= y < self.world_height):
            return 0.0
        gx = x / self.cell_size - 0.5
        gy = y / self.cell_size - 0.5
        x0 = math.floor(gx)
        y0 = math.floor(gy)
        targets: list[tuple[int, int, float]] = []
        for row, wy in ((y0, 1.0 - (gy - y0)), (y0 + 1, gy - y0)):
            if not 0 <= row < self.height_cells:
                continue
            for col, wx in ((x0, 1.0 - (gx - x0)), (x0 + 1, gx - x0)):
                if not 0 <= col < self.width_cells or self.blocked[row, col]:
                    continue
                weight = wx * wy
                if weight > 0.0:
                    targets.append((row, col, weight))
        total_weight = sum(weight for _, _, weight in targets)
        if total_weight <= 0.0:
            return 0.0
        for row, col, weight in targets:
            self.pending[row, col] += np.float32(amount * weight / total_weight)
        return amount

    def update(self, dt: float, diffusion_rate: float, evaporation_rate: float) -> None:
        if dt <= 0.0:
            raise ValueError("field dt must be positive")
        mix = 1.0 - math.exp(-diffusion_rate * dt)
        decay = math.exp(-evaporation_rate * dt)
        current = self.values

        up = np.empty_like(current)
        down = np.empty_like(current)
        left = np.empty_like(current)
        right = np.empty_like(current)
        up[0, :] = current[0, :]
        up[1:, :] = current[:-1, :]
        down[-1, :] = current[-1, :]
        down[:-1, :] = current[1:, :]
        left[:, 0] = current[:, 0]
        left[:, 1:] = current[:, :-1]
        right[:, -1] = current[:, -1]
        right[:, :-1] = current[:, 1:]

        blocked_up = np.empty_like(self.blocked)
        blocked_down = np.empty_like(self.blocked)
        blocked_left = np.empty_like(self.blocked)
        blocked_right = np.empty_like(self.blocked)
        blocked_up[0, :] = True
        blocked_up[1:, :] = self.blocked[:-1, :]
        blocked_down[-1, :] = True
        blocked_down[:-1, :] = self.blocked[1:, :]
        blocked_left[:, 0] = True
        blocked_left[:, 1:] = self.blocked[:, :-1]
        blocked_right[:, -1] = True
        blocked_right[:, :-1] = self.blocked[:, 1:]

        up = np.where(blocked_up, current, up)
        down = np.where(blocked_down, current, down)
        left = np.where(blocked_left, current, left)
        right = np.where(blocked_right, current, right)
        neighbor_average = (up + down + left + right) * np.float32(0.25)

        next_values = decay * ((1.0 - mix) * current + mix * neighbor_average)
        next_values += self.pending
        np.clip(next_values, 0.0, self.max_value, out=next_values)
        next_values[self.blocked] = 0.0
        if self.cutoff > 0.0:
            next_values[next_values < self.cutoff] = 0.0
        self.values = next_values.astype(np.float32, copy=False)
        self.pending.fill(0.0)
        self.revision += 1

    @property
    def total(self) -> float:
        return float(np.sum(self.values, dtype=np.float64))
