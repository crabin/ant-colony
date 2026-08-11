"""Shared domain types for interactive world editing."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class EditableEntityKind(StrEnum):
    NEST = "nest"
    FOOD = "food"
    OBSTACLE = "obstacle"


@dataclass(frozen=True, slots=True)
class EditableEntityRef:
    kind: EditableEntityKind
    entity_id: int | None = None

    @classmethod
    def nest(cls) -> EditableEntityRef:
        return cls(EditableEntityKind.NEST)

    @classmethod
    def food(cls, entity_id: int) -> EditableEntityRef:
        return cls(EditableEntityKind.FOOD, entity_id)

    @classmethod
    def obstacle(cls, entity_id: int) -> EditableEntityRef:
        return cls(EditableEntityKind.OBSTACLE, entity_id)


@dataclass(frozen=True, slots=True)
class PlacementResult:
    valid: bool
    reason: str = ""


@dataclass(frozen=True, slots=True)
class DragPreview:
    entity: EditableEntityRef
    x: float
    y: float
    placement: PlacementResult


def circles_overlap(
    first_x: float,
    first_y: float,
    first_radius: float,
    second_x: float,
    second_y: float,
    second_radius: float,
) -> bool:
    dx = first_x - second_x
    dy = first_y - second_y
    radius = first_radius + second_radius
    return dx * dx + dy * dy < radius * radius


def circle_overlaps_obstacle(x: float, y: float, radius: float, obstacle: object) -> bool:
    from .entities import CircleObstacle, RectObstacle

    if isinstance(obstacle, CircleObstacle):
        return circles_overlap(x, y, radius, obstacle.x, obstacle.y, obstacle.radius)
    if isinstance(obstacle, RectObstacle):
        closest_x = min(max(x, obstacle.x), obstacle.x + obstacle.width)
        closest_y = min(max(y, obstacle.y), obstacle.y + obstacle.height)
        dx = x - closest_x
        dy = y - closest_y
        return dx * dx + dy * dy < radius * radius
    raise TypeError(f"unsupported obstacle type: {type(obstacle).__name__}")


def obstacles_overlap(first: object, second: object) -> bool:
    from .entities import CircleObstacle, RectObstacle

    if isinstance(first, CircleObstacle):
        return circle_overlaps_obstacle(first.x, first.y, first.radius, second)
    if isinstance(second, CircleObstacle):
        return circle_overlaps_obstacle(second.x, second.y, second.radius, first)
    if isinstance(first, RectObstacle) and isinstance(second, RectObstacle):
        return not (
            first.x + first.width <= second.x
            or second.x + second.width <= first.x
            or first.y + first.height <= second.y
            or second.y + second.height <= first.y
        )
    raise TypeError(f"unsupported obstacle types: {type(first).__name__}, {type(second).__name__}")
