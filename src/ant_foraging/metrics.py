"""Simulation metrics and optional CSV recording."""

from __future__ import annotations

import csv
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO


@dataclass(slots=True)
class SimulationMetrics:
    simulation_time: float = 0.0
    total_distance: float = 0.0
    completed_trips: int = 0
    first_delivery_time: float | None = None
    stuck_events: int = 0
    field_updates: int = 0
    delivery_times: deque[float] = field(default_factory=lambda: deque(maxlen=10_000))

    def record_delivery(self) -> None:
        self.completed_trips += 1
        if self.first_delivery_time is None:
            self.first_delivery_time = self.simulation_time
        self.delivery_times.append(self.simulation_time)

    def delivery_rate(self, window_seconds: float = 30.0) -> float:
        if not self.delivery_times or window_seconds <= 0.0:
            return 0.0
        cutoff = self.simulation_time - window_seconds
        count = sum(1 for value in self.delivery_times if value >= cutoff)
        active_window = min(window_seconds, max(self.simulation_time, 1.0e-9))
        return count / active_window


class CsvMetricsWriter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._file: TextIO | None = None
        self._writer: csv.writer | None = None

    def __enter__(self) -> CsvMetricsWriter:
        self._file = self.path.open("w", encoding="utf-8", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(
            ["simulation_time", "ants", "searching", "returning", "remaining", "delivered"]
        )
        return self

    def write(self, summary: dict[str, int | float | str | None]) -> None:
        if self._writer is None:
            raise RuntimeError("CsvMetricsWriter must be used as a context manager")
        self._writer.writerow(
            [
                summary["simulation_time"],
                summary["ants"],
                summary["searching"],
                summary["returning"],
                summary["remaining_food"],
                summary["delivered_food"],
            ]
        )

    def __exit__(self, *_: object) -> None:
        if self._file is not None:
            self._file.close()
