"""Deterministic orchestration of the ant-foraging world."""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace
from typing import Any

import numpy as np

from .behavior import SteeringDecision, choose_steering, move_with_collision, normalize_angle
from .collision import CollisionMap
from .config import SimulationConfig
from .editing import (
    EditableEntityKind,
    EditableEntityRef,
    PlacementResult,
    circle_overlaps_obstacle,
    circles_overlap,
    obstacles_overlap,
)
from .entities import (
    Ant,
    AntState,
    CircleObstacle,
    FoodSource,
    Nest,
    Obstacle,
    RectObstacle,
)
from .fields import PheromoneField
from .metrics import SimulationMetrics
from .scenarios import Scenario, clone_scenario_layout, create_scenario


class Simulation:
    """The single owner of mutable domain state."""

    def __init__(
        self,
        config: SimulationConfig | None = None,
        scenario: str = "open",
    ) -> None:
        self.config = (config or SimulationConfig()).copy()
        self.scenario_name = scenario
        self.rng = np.random.default_rng(self.config.seed)
        self._next_ant_id = 1
        self.field_accumulator = 0.0
        self.last_decisions: dict[int, SteeringDecision] = {}
        preset = create_scenario(scenario, self.config)
        self._layout = clone_scenario_layout(preset, self.config)
        self._load_scenario(clone_scenario_layout(self._layout, self.config))

    def _load_scenario(self, scenario: Scenario) -> None:
        self.scenario = scenario
        self.nest = scenario.nest
        self.food_sources = scenario.food_sources
        self.obstacles = scenario.obstacles
        self.ants: list[Ant] = []
        self.collision = CollisionMap(
            self.config.world_width,
            self.config.world_height,
            self.config.cell_size,
            self.obstacles,
        )
        field_args = (
            self.config.world_width,
            self.config.world_height,
            self.config.cell_size,
            self.collision.blocked,
        )
        field_kwargs = {
            "max_value": self.config.pheromone_max,
            "cutoff": self.config.pheromone_cutoff,
        }
        self.home_field = PheromoneField(*field_args, **field_kwargs)
        self.food_field = PheromoneField(*field_args, **field_kwargs)
        self.metrics = SimulationMetrics()
        self.field_accumulator = 0.0
        self.last_decisions.clear()
        self._next_ant_id = 1
        self._initial_food = sum(food.initial_amount for food in self.food_sources)

    def reset(
        self,
        seed: int | None = None,
        scenario: str | None = None,
        *,
        restore_preset: bool = False,
    ) -> None:
        """Reset runtime state while preserving the edited layout by default."""

        if seed is not None:
            self.config.seed = int(seed)
            self.config.validate()
        if scenario is not None:
            self.scenario_name = scenario
            self._layout = clone_scenario_layout(
                create_scenario(self.scenario_name, self.config),
                self.config,
            )
        elif restore_preset:
            self._layout = clone_scenario_layout(
                create_scenario(self.scenario_name, self.config),
                self.config,
            )
        self.rng = np.random.default_rng(self.config.seed)
        self._load_scenario(clone_scenario_layout(self._layout, self.config))

    def restore_preset(self) -> None:
        """Discard layout edits and restart the current built-in scenario."""

        self.reset(restore_preset=True)

    def get_entity(
        self,
        ref: EditableEntityRef,
    ) -> Nest | FoodSource | Obstacle:
        if ref.kind is EditableEntityKind.NEST:
            return self.nest
        if ref.kind is EditableEntityKind.FOOD:
            return next(
                (food for food in self.food_sources if food.id == ref.entity_id),
                None,
            ) or self._missing_entity(ref)
        if ref.kind is EditableEntityKind.OBSTACLE:
            return next(
                (obstacle for obstacle in self.obstacles if obstacle.id == ref.entity_id),
                None,
            ) or self._missing_entity(ref)
        return self._missing_entity(ref)

    @staticmethod
    def _missing_entity(ref: EditableEntityRef) -> Any:
        raise ValueError(f"editable entity no longer exists: {ref.kind.value} {ref.entity_id}")

    def entity_anchor(self, ref: EditableEntityRef) -> tuple[float, float]:
        entity = self.get_entity(ref)
        return float(entity.x), float(entity.y)

    def entity_label(self, ref: EditableEntityRef) -> str:
        if ref.kind is EditableEntityKind.NEST:
            return "蚁穴"
        if ref.kind is EditableEntityKind.FOOD:
            return f"食物 {ref.entity_id}"
        return f"障碍物 {ref.entity_id}"

    def entity_at(self, x: float, y: float, margin: float = 6.0) -> EditableEntityRef | None:
        if self.nest.contains(x, y, margin):
            return EditableEntityRef.nest()
        for food in reversed(self.food_sources):
            if food.contains(x, y, margin):
                return EditableEntityRef.food(food.id)
        for obstacle in reversed(self.obstacles):
            if obstacle.contains(x, y, margin):
                return EditableEntityRef.obstacle(obstacle.id)
        return None

    def validate_entity_position(
        self,
        ref: EditableEntityRef,
        x: float,
        y: float,
    ) -> PlacementResult:
        if not math.isfinite(x) or not math.isfinite(y):
            return PlacementResult(False, "坐标必须是有限数值")
        try:
            entity = self.get_entity(ref)
        except ValueError as exc:
            return PlacementResult(False, str(exc))
        if math.isclose(float(entity.x), x, abs_tol=1.0e-9) and math.isclose(
            float(entity.y), y, abs_tol=1.0e-9
        ):
            return PlacementResult(True)

        if ref.kind is EditableEntityKind.NEST:
            return self._validate_nest_position(float(x), float(y))
        if ref.kind is EditableEntityKind.FOOD:
            assert isinstance(entity, FoodSource)
            return self._validate_food_position(entity, float(x), float(y))
        assert isinstance(entity, (RectObstacle, CircleObstacle))
        candidate = replace(entity, x=float(x), y=float(y))
        return self._validate_obstacle_position(candidate)

    def move_entity(self, ref: EditableEntityRef, x: float, y: float) -> None:
        placement = self.validate_entity_position(ref, x, y)
        if not placement.valid:
            raise ValueError(placement.reason)
        entity = self.get_entity(ref)
        x = float(x)
        y = float(y)
        if ref.kind is EditableEntityKind.NEST:
            assert isinstance(entity, Nest)
            entity.x, entity.y = x, y
            self._layout.nest.x, self._layout.nest.y = x, y
        elif ref.kind is EditableEntityKind.FOOD:
            assert isinstance(entity, FoodSource)
            entity.x, entity.y = x, y
            layout_food = next(food for food in self._layout.food_sources if food.id == entity.id)
            layout_food.x, layout_food.y = x, y
        else:
            assert isinstance(entity, (RectObstacle, CircleObstacle))
            candidate = replace(entity, x=x, y=y)
            obstacles = [candidate if item.id == entity.id else item for item in self.obstacles]
            self._rebuild_spatial_state(obstacles)
            self._layout.obstacles = [
                candidate if item.id == entity.id else item for item in self._layout.obstacles
            ]

    def _validate_circle_bounds(
        self, x: float, y: float, radius: float, label: str
    ) -> PlacementResult:
        if x - radius < 0.0 or y - radius < 0.0:
            return PlacementResult(False, f"{label}不能移出世界边界")
        if x + radius >= self.config.world_width or y + radius >= self.config.world_height:
            return PlacementResult(False, f"{label}不能移出世界边界")
        return PlacementResult(True)

    def _overlaps_ant(self, x: float, y: float, radius: float) -> bool:
        return any(
            circles_overlap(x, y, radius, ant.x, ant.y, self.config.ant_radius) for ant in self.ants
        )

    def _validate_nest_position(self, x: float, y: float) -> PlacementResult:
        bounds = self._validate_circle_bounds(x, y, self.nest.radius, "蚁穴")
        if not bounds.valid:
            return bounds
        if any(
            circles_overlap(x, y, self.nest.radius, food.x, food.y, food.radius)
            for food in self.food_sources
        ):
            return PlacementResult(False, "蚁穴不能与食物源重叠")
        if any(circle_overlaps_obstacle(x, y, self.nest.radius, item) for item in self.obstacles):
            return PlacementResult(False, "蚁穴不能与障碍物重叠")
        if self._overlaps_ant(x, y, self.nest.radius):
            return PlacementResult(False, "蚁穴目标位置存在蚂蚁")
        spawn_radius = self.nest.radius + self.config.ant_radius + 1.0
        has_spawn_direction = any(
            self.collision.is_position_free(
                x + math.cos(angle) * spawn_radius,
                y + math.sin(angle) * spawn_radius,
                self.config.ant_radius,
            )
            for angle in (math.tau * index / 72 for index in range(72))
        )
        if not has_spawn_direction:
            return PlacementResult(False, "蚁穴在该位置没有可用生成出口")
        return PlacementResult(True)

    def _validate_food_position(self, food: FoodSource, x: float, y: float) -> PlacementResult:
        bounds = self._validate_circle_bounds(x, y, food.radius, f"食物 {food.id}")
        if not bounds.valid:
            return bounds
        if circles_overlap(x, y, food.radius, self.nest.x, self.nest.y, self.nest.radius):
            return PlacementResult(False, "食物源不能与蚁穴重叠")
        if any(
            other.id != food.id
            and circles_overlap(x, y, food.radius, other.x, other.y, other.radius)
            for other in self.food_sources
        ):
            return PlacementResult(False, "食物源之间不能重叠")
        if any(circle_overlaps_obstacle(x, y, food.radius, item) for item in self.obstacles):
            return PlacementResult(False, "食物源不能与障碍物重叠")
        if self._overlaps_ant(x, y, food.radius):
            return PlacementResult(False, "食物源目标位置存在蚂蚁")
        return PlacementResult(True)

    def _validate_obstacle_position(self, candidate: Obstacle) -> PlacementResult:
        if isinstance(candidate, RectObstacle):
            if (
                candidate.x < 0.0
                or candidate.y < 0.0
                or candidate.x + candidate.width >= self.config.world_width
                or candidate.y + candidate.height >= self.config.world_height
            ):
                return PlacementResult(False, "障碍物不能移出世界边界")
        elif isinstance(candidate, CircleObstacle):
            bounds = self._validate_circle_bounds(
                candidate.x, candidate.y, candidate.radius, "障碍物"
            )
            if not bounds.valid:
                return bounds
        if circle_overlaps_obstacle(self.nest.x, self.nest.y, self.nest.radius, candidate):
            return PlacementResult(False, "障碍物不能覆盖蚁穴")
        if any(
            circle_overlaps_obstacle(food.x, food.y, food.radius, candidate)
            for food in self.food_sources
        ):
            return PlacementResult(False, "障碍物不能覆盖食物源")
        if any(
            other.id != candidate.id and obstacles_overlap(candidate, other)
            for other in self.obstacles
        ):
            return PlacementResult(False, "障碍物之间不能重叠")
        if any(
            circle_overlaps_obstacle(ant.x, ant.y, self.config.ant_radius, candidate)
            for ant in self.ants
        ):
            return PlacementResult(False, "障碍物目标位置存在蚂蚁")
        return PlacementResult(True)

    def _rebuild_spatial_state(self, obstacles: list[Obstacle]) -> None:
        collision = CollisionMap(
            self.config.world_width,
            self.config.world_height,
            self.config.cell_size,
            obstacles,
        )
        self.collision = collision
        self.obstacles = obstacles
        self.scenario.obstacles = obstacles
        self.home_field.set_blocked(collision.blocked)
        self.food_field.set_blocked(collision.blocked)

    def add_ant(
        self,
        x: float,
        y: float,
        heading: float,
        *,
        state: AntState = AntState.SEARCHING,
        carrying_food: bool = False,
    ) -> Ant:
        if not self.collision.is_position_free(x, y, self.config.ant_radius):
            raise ValueError("cannot add ant at blocked position")
        ant = Ant(
            id=self._next_ant_id,
            x=float(x),
            y=float(y),
            heading=normalize_angle(heading),
            state=state,
            carrying_food=carrying_food,
            home_budget=self.config.home_budget_initial,
            food_budget=self.config.food_budget_initial,
        )
        self._next_ant_id += 1
        self.ants.append(ant)
        return ant

    def _spawn_ant(self) -> bool:
        for _ in range(32):
            angle = float(self.rng.uniform(0.0, math.tau))
            radius = self.nest.radius + self.config.ant_radius + 1.0
            x = self.nest.x + math.cos(angle) * radius
            y = self.nest.y + math.sin(angle) * radius
            if self.collision.is_position_free(x, y, self.config.ant_radius):
                heading = angle + float(self.rng.normal(0.0, math.radians(12.0)))
                self.add_ant(x, y, heading)
                return True
        return False

    def _spawn_due_ants(self, dt: float) -> None:
        self.nest.spawn_rate = self.config.spawn_rate
        self._layout.nest.spawn_rate = self.config.spawn_rate
        self.nest.spawn_credit = min(
            self.nest.spawn_credit + self.nest.spawn_rate * dt,
            max(1.0, self.config.spawn_rate * 2.0),
        )
        available_slots = self.config.max_ants - len(self.ants)
        due = min(int(self.nest.spawn_credit + 1.0e-12), max(0, available_slots))
        for _ in range(due):
            if not self._spawn_ant():
                break
            self.nest.spawn_credit -= 1.0

    def _deposit_for_movement(
        self,
        ant: Ant,
        state_before_move: AntState,
        dt: float,
        distance: float,
    ) -> None:
        if distance <= 0.0:
            return
        x = (ant.previous_x + ant.x) * 0.5 if ant.previous_x is not None else ant.x
        y = (ant.previous_y + ant.y) * 0.5 if ant.previous_y is not None else ant.y
        decay = self.config.budget_decay_per_pixel * distance
        if state_before_move is AntState.SEARCHING:
            budget = ant.home_budget
            self.home_field.deposit(x, y, self.config.home_deposit_rate * budget * dt)
            ant.home_budget = max(0.0, budget - decay)
        else:
            budget = ant.food_budget
            self.food_field.deposit(x, y, self.config.food_deposit_rate * budget * dt)
            ant.food_budget = max(0.0, budget - decay)

    def _resolve_interaction(self, ant: Ant) -> None:
        if ant.state is AntState.SEARCHING:
            for food in self.food_sources:
                if food.remaining > 0 and food.contains(ant.x, ant.y, self.config.ant_radius):
                    if food.take_one():
                        ant.state = AntState.RETURNING
                        ant.carrying_food = True
                        ant.state_age = 0.0
                        ant.food_budget = self.config.food_budget_initial
                        ant.heading = normalize_angle(ant.heading + math.pi)
                    return
        elif self.nest.contains(ant.x, ant.y, self.config.ant_radius):
            if ant.carrying_food:
                self.nest.delivered_food += 1
                self.metrics.record_delivery()
            ant.state = AntState.SEARCHING
            ant.carrying_food = False
            ant.state_age = 0.0
            ant.home_budget = self.config.home_budget_initial
            ant.heading = normalize_angle(ant.heading + math.pi)

    def step(self, dt: float | None = None) -> None:
        dt = self.config.fixed_dt if dt is None else float(dt)
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("simulation dt must be a positive finite number")
        self.metrics.simulation_time += dt
        self._spawn_due_ants(dt)

        self.last_decisions.clear()
        for ant in self.ants:
            ant.age += dt
            ant.state_age += dt
            state_before_move = ant.state
            target_field = self.food_field if ant.state is AntState.SEARCHING else self.home_field
            decision = choose_steering(
                ant,
                target_field,
                self.collision,
                self.nest,
                self.config,
                self.rng,
                dt,
            )
            distance, entered_escape = move_with_collision(
                ant,
                decision.desired_heading,
                self.collision,
                self.config,
                dt,
            )
            if entered_escape:
                self.metrics.stuck_events += 1
            ant.distance_travelled += distance
            self.metrics.total_distance += distance
            self._deposit_for_movement(ant, state_before_move, dt, distance)
            self._resolve_interaction(ant)
            self.last_decisions[ant.id] = decision

        self.field_accumulator += dt
        field_dt = self.config.field_dt
        field_updates = 0
        while self.field_accumulator + 1.0e-12 >= field_dt:
            self.home_field.update(
                field_dt,
                self.config.diffusion_rate,
                self.config.evaporation_rate,
            )
            self.food_field.update(
                field_dt,
                self.config.diffusion_rate,
                self.config.evaporation_rate,
            )
            self.field_accumulator -= field_dt
            field_updates += 1
        self.metrics.field_updates += field_updates

        if self.config.debug_checks:
            self.assert_invariants()

    def run_steps(self, steps: int, dt: float | None = None) -> None:
        if steps < 0:
            raise ValueError("steps cannot be negative")
        for _ in range(steps):
            self.step(dt)

    @property
    def remaining_food(self) -> int:
        return sum(food.remaining for food in self.food_sources)

    @property
    def carrying_food(self) -> int:
        return sum(1 for ant in self.ants if ant.carrying_food)

    @property
    def searching_ants(self) -> int:
        return sum(1 for ant in self.ants if ant.state is AntState.SEARCHING)

    @property
    def returning_ants(self) -> int:
        return len(self.ants) - self.searching_ants

    def assert_invariants(self) -> None:
        if self.remaining_food < 0:
            raise AssertionError("food inventory became negative")
        if (
            self._initial_food
            != self.remaining_food + self.carrying_food + self.nest.delivered_food
        ):
            raise AssertionError("food conservation invariant failed")
        if (
            not np.isfinite(self.home_field.values).all()
            or not np.isfinite(self.food_field.values).all()
        ):
            raise AssertionError("pheromone field contains NaN or Inf")
        for ant in self.ants:
            if not math.isfinite(ant.x + ant.y + ant.heading):
                raise AssertionError(f"ant {ant.id} contains a non-finite value")
            if not self.collision.is_position_free(ant.x, ant.y, self.config.ant_radius):
                raise AssertionError(f"ant {ant.id} is outside the free world")
            if ant.carrying_food != (ant.state is AntState.RETURNING):
                raise AssertionError(f"ant {ant.id} state/carrying mismatch")

    def summary(self) -> dict[str, int | float | str | None]:
        return {
            "scenario": self.scenario_name,
            "seed": self.config.seed,
            "simulation_time": round(self.metrics.simulation_time, 6),
            "ants": len(self.ants),
            "searching": self.searching_ants,
            "returning": self.returning_ants,
            "remaining_food": self.remaining_food,
            "carrying_food": self.carrying_food,
            "delivered_food": self.nest.delivered_food,
            "delivery_rate": self.metrics.delivery_rate(),
            "first_delivery_time": self.metrics.first_delivery_time,
            "home_pheromone": self.home_field.total,
            "food_pheromone": self.food_field.total,
            "stuck_events": self.metrics.stuck_events,
        }

    def state_digest(self) -> str:
        """Return a stable, quantized digest suitable for determinism tests."""

        digest = hashlib.sha256()
        digest.update(self.scenario_name.encode("utf-8"))
        digest.update(str(self.config.seed).encode("ascii"))
        digest.update(
            (f"nest:{self.nest.x:.6f}:{self.nest.y:.6f}:{self.nest.radius:.6f};").encode("ascii")
        )
        for food in self.food_sources:
            digest.update(
                (
                    f"food:{food.id}:{food.x:.6f}:{food.y:.6f}:{food.radius:.6f}:"
                    f"{food.initial_amount}:{food.remaining};"
                ).encode("ascii")
            )
        for obstacle in self.obstacles:
            if isinstance(obstacle, RectObstacle):
                geometry = (
                    f"rect:{obstacle.id}:{obstacle.x:.6f}:{obstacle.y:.6f}:"
                    f"{obstacle.width:.6f}:{obstacle.height:.6f};"
                )
            else:
                assert isinstance(obstacle, CircleObstacle)
                geometry = (
                    f"circle:{obstacle.id}:{obstacle.x:.6f}:{obstacle.y:.6f}:{obstacle.radius:.6f};"
                )
            digest.update(geometry.encode("ascii"))
        for ant in self.ants:
            digest.update(
                (
                    f"{ant.id}:{ant.state.value}:{int(ant.carrying_food)}:"
                    f"{ant.x:.6f}:{ant.y:.6f}:{ant.heading:.6f}:"
                    f"{ant.home_budget:.6f}:{ant.food_budget:.6f};"
                ).encode("ascii")
            )
        digest.update(np.round(self.home_field.values, 6).tobytes())
        digest.update(np.round(self.food_field.values, 6).tobytes())
        digest.update(str(self.summary()).encode("utf-8"))
        return digest.hexdigest()

    def nearest_ant(self, x: float, y: float, max_distance: float = 20.0) -> Ant | None:
        best: Ant | None = None
        best_distance = max_distance
        for ant in self.ants:
            distance = math.hypot(ant.x - x, ant.y - y)
            if distance < best_distance:
                best = ant
                best_distance = distance
        return best

    def update_config(self, **changes: Any) -> None:
        """Apply validated live-safe configuration fields."""

        reset_only = {"world_width", "world_height", "cell_size", "ant_radius", "fixed_dt"}
        if reset_only.intersection(changes):
            names = ", ".join(sorted(reset_only.intersection(changes)))
            raise ValueError(f"reset-only configuration cannot be changed live: {names}")
        candidate = self.config.copy(**changes)
        for name in changes:
            setattr(self.config, name, getattr(candidate, name))
        self.nest.spawn_rate = self.config.spawn_rate
        self._layout.nest.spawn_rate = self.config.spawn_rate
