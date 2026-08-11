"""Local sensing, stochastic steering, collision response, and escape behavior."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .collision import CollisionMap
from .config import SimulationConfig
from .entities import Ant, AntState, Nest
from .fields import PheromoneField

TAU = math.tau


def normalize_angle(angle: float) -> float:
    return angle % TAU


def signed_angle_delta(target: float, current: float) -> float:
    return (target - current + math.pi) % TAU - math.pi


@dataclass(frozen=True, slots=True)
class ProbeReading:
    angle: float
    x: float
    y: float
    value: float
    blocked: bool


@dataclass(frozen=True, slots=True)
class SteeringDecision:
    desired_heading: float
    probes: tuple[ProbeReading, ProbeReading, ProbeReading]
    used_pheromone: bool
    used_homing_fallback: bool


def read_probes(
    ant: Ant,
    field: PheromoneField,
    collision: CollisionMap,
    config: SimulationConfig,
) -> tuple[ProbeReading, ProbeReading, ProbeReading]:
    readings: list[ProbeReading] = []
    for offset in (-config.sensor_angle, 0.0, config.sensor_angle):
        angle = ant.heading + offset
        x = ant.x + math.cos(angle) * config.sensor_distance
        y = ant.y + math.sin(angle) * config.sensor_distance
        free = collision.is_probe_free(x, y)
        readings.append(
            ProbeReading(
                angle=normalize_angle(angle),
                x=x,
                y=y,
                value=field.sample(x, y) if free else 0.0,
                blocked=not free,
            )
        )
    return readings[0], readings[1], readings[2]


def _weighted_heading(primary: float, secondary: float, secondary_weight: float) -> float:
    px = math.cos(primary)
    py = math.sin(primary)
    sx = math.cos(secondary)
    sy = math.sin(secondary)
    return normalize_angle(
        math.atan2(
            py * (1.0 - secondary_weight) + sy * secondary_weight,
            px * (1.0 - secondary_weight) + sx * secondary_weight,
        )
    )


def choose_steering(
    ant: Ant,
    target_field: PheromoneField,
    collision: CollisionMap,
    nest: Nest,
    config: SimulationConfig,
    rng: np.random.Generator,
    dt: float,
) -> SteeringDecision:
    """Choose a local desired direction without mutating world position."""

    probes = read_probes(ant, target_field, collision, config)
    usable_signal = max(reading.value for reading in probes) >= config.pheromone_threshold
    escaping = ant.escape_ticks > 0

    desired = ant.heading
    if usable_signal and not escaping:
        logits: list[float] = []
        for index, reading in enumerate(probes):
            if reading.blocked:
                logits.append(-1.0e9)
                continue
            response = math.log1p(
                max(0.0, reading.value - config.pheromone_threshold)
                / max(config.pheromone_threshold, 1.0e-9)
            )
            response = response**config.pheromone_alpha
            score = config.pheromone_weight * response
            if index == 1:
                score += config.inertia_bonus
            score += config.exploration_epsilon
            logits.append(score / config.softmax_temperature)
        finite_logits = np.asarray(logits, dtype=np.float64)
        finite_logits -= np.max(finite_logits)
        probabilities = np.exp(np.clip(finite_logits, -80.0, 0.0))
        probabilities /= probabilities.sum()
        chosen = int(rng.choice(3, p=probabilities))
        desired = probes[chosen].angle
        ant.wander *= config.wander_memory
    else:
        noise_scale = config.random_turn_rate
        if escaping:
            noise_scale *= config.escape_noise_multiplier
        innovation = float(rng.normal(0.0, noise_scale))
        ant.wander = config.wander_memory * ant.wander + (1.0 - config.wander_memory) * innovation
        desired = normalize_angle(ant.heading + ant.wander * dt)

    used_fallback = False
    fallback_needed = (
        ant.state is AntState.RETURNING
        and config.homing_fallback_strength > 0.0
        and (
            not usable_signal
            or ant.stuck_ticks >= config.stuck_threshold
            or ant.state_age >= config.homing_fallback_delay
        )
    )
    if fallback_needed:
        nest_heading = math.atan2(nest.y - ant.y, nest.x - ant.x)
        strength = config.homing_fallback_strength
        if usable_signal and ant.stuck_ticks < config.stuck_threshold:
            strength *= 0.35
        desired = _weighted_heading(desired, nest_heading, strength)
        used_fallback = True

    turn = signed_angle_delta(desired, ant.heading)
    max_turn = config.max_turn_rate * dt
    turn = min(max(turn, -max_turn), max_turn)
    desired = normalize_angle(ant.heading + turn)
    return SteeringDecision(desired, probes, usable_signal and not escaping, used_fallback)


def move_with_collision(
    ant: Ant,
    desired_heading: float,
    collision: CollisionMap,
    config: SimulationConfig,
    dt: float,
) -> tuple[float, bool]:
    """Move an ant, returning (distance_moved, newly_entered_escape_mode)."""

    distance = config.ant_speed * dt
    candidates = [desired_heading]
    candidates.extend(
        desired_heading + math.radians(offset) for offset in config.collision_retry_degrees
    )
    previous_x, previous_y = ant.x, ant.y
    moved = False
    for angle in candidates:
        x = previous_x + math.cos(angle) * distance
        y = previous_y + math.sin(angle) * distance
        if collision.is_position_free(x, y, config.ant_radius):
            ant.previous_x = previous_x
            ant.previous_y = previous_y
            ant.x = x
            ant.y = y
            ant.heading = normalize_angle(angle)
            moved = True
            break

    entered_escape = False
    if moved:
        ant.stuck_ticks = 0
        if ant.escape_ticks > 0:
            ant.escape_ticks -= 1
        return math.hypot(ant.x - previous_x, ant.y - previous_y), False

    ant.previous_x = previous_x
    ant.previous_y = previous_y
    ant.stuck_ticks += 1
    ant.heading = normalize_angle(ant.heading + config.max_turn_rate * dt)
    if ant.stuck_ticks >= config.stuck_threshold and ant.escape_ticks <= 0:
        ant.escape_ticks = config.escape_duration
        ant.wander = config.random_turn_rate * config.escape_noise_multiplier
        entered_escape = True
    elif ant.escape_ticks > 0:
        ant.escape_ticks -= 1
    return 0.0, entered_escape
