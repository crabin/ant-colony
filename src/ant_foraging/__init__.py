"""Ant-colony foraging simulation package."""

from .config import SimulationConfig
from .entities import Ant, AntState, FoodSource, Nest
from .simulation import Simulation

__all__ = [
    "Ant",
    "AntState",
    "FoodSource",
    "Nest",
    "Simulation",
    "SimulationConfig",
]

__version__ = "0.1.0"
