"""Small dependency-free Pygame control widgets."""

from __future__ import annotations

import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from dataclasses import dataclass
from typing import Any

import pygame

from .editing import EditableEntityRef
from .renderer import PheromoneLayer
from .simulation import Simulation


def find_ui_font_path() -> str | None:
    """Return a locally installed font with broad CJK coverage when available."""

    candidates = (
        "Hiragino Sans GB",
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "WenQuanYi Micro Hei",
        "Arial Unicode MS",
        "DejaVu Sans",
    )
    for candidate in candidates:
        path = pygame.font.match_font(candidate)
        if path:
            return path
    known_paths = (
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    )
    return next((path for path in known_paths if os.path.exists(path)), None)


@dataclass(frozen=True, slots=True)
class ControlAction:
    kind: str
    value: Any = None


@dataclass(slots=True)
class Button:
    rect: pygame.Rect
    label: str
    action: ControlAction

    def handle(self, event: pygame.event.Event) -> ControlAction | None:
        if (
            event.type == pygame.MOUSEBUTTONDOWN
            and event.button == 1
            and self.rect.collidepoint(event.pos)
        ):
            return self.action
        return None

    def draw(
        self,
        surface: pygame.Surface,
        font: pygame.font.Font,
        *,
        active: bool = False,
    ) -> None:
        color = (75, 114, 165) if active else (52, 57, 69)
        pygame.draw.rect(surface, color, self.rect, border_radius=5)
        pygame.draw.rect(surface, (96, 104, 122), self.rect, 1, border_radius=5)
        text = font.render(self.label, True, (238, 241, 247))
        surface.blit(text, text.get_rect(center=self.rect.center))


@dataclass(slots=True)
class Slider:
    rect: pygame.Rect
    label: str
    field_name: str
    minimum: float
    maximum: float
    integer: bool = False
    dragging: bool = False

    def _value_from_x(self, x: int) -> float | int:
        ratio = min(max((x - self.rect.left) / max(self.rect.width, 1), 0.0), 1.0)
        value = self.minimum + ratio * (self.maximum - self.minimum)
        return int(round(value)) if self.integer else round(value, 3)

    def handle(self, event: pygame.event.Event) -> ControlAction | None:
        track_rect = self.rect.inflate(0, 12)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if track_rect.collidepoint(event.pos):
                self.dragging = True
                return ControlAction("config", (self.field_name, self._value_from_x(event.pos[0])))
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            return ControlAction("config", (self.field_name, self._value_from_x(event.pos[0])))
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
        return None

    def draw(
        self,
        surface: pygame.Surface,
        font: pygame.font.Font,
        value: float | int,
    ) -> None:
        value_text = f"{int(value)}" if self.integer else f"{float(value):.2f}"
        label_surface = font.render(f"{self.label}  {value_text}", True, (205, 210, 222))
        surface.blit(label_surface, (self.rect.left, self.rect.top - 17))
        pygame.draw.rect(surface, (45, 49, 59), self.rect, border_radius=3)
        ratio = (float(value) - self.minimum) / (self.maximum - self.minimum)
        ratio = min(max(ratio, 0.0), 1.0)
        filled = self.rect.copy()
        filled.width = round(self.rect.width * ratio)
        pygame.draw.rect(surface, (76, 159, 205), filled, border_radius=3)
        knob_x = self.rect.left + round(self.rect.width * ratio)
        pygame.draw.circle(surface, (226, 232, 242), (knob_x, self.rect.centery), 5)


@dataclass(slots=True)
class SeedInput:
    rect: pygame.Rect
    text: str
    active: bool = False

    def handle(self, event: pygame.event.Event) -> ControlAction | None:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.active = self.rect.collidepoint(event.pos)
            return None
        if not self.active or event.type != pygame.KEYDOWN:
            return None
        if event.key == pygame.K_RETURN:
            self.active = False
            if self.text:
                return ControlAction("seed", int(self.text))
        elif event.key == pygame.K_ESCAPE:
            self.active = False
        elif event.key == pygame.K_BACKSPACE:
            self.text = self.text[:-1]
        elif event.unicode.isdigit() and len(self.text) < 10:
            self.text += event.unicode
        return None

    def draw(self, surface: pygame.Surface, font: pygame.font.Font) -> None:
        color = (90, 153, 196) if self.active else (70, 75, 88)
        pygame.draw.rect(surface, (31, 34, 42), self.rect, border_radius=4)
        pygame.draw.rect(surface, color, self.rect, 1, border_radius=4)
        shown = self.text or "0"
        surface.blit(font.render(shown, True, (235, 238, 245)), (self.rect.x + 6, self.rect.y + 4))


class ControlPanel:
    BACKGROUND = (28, 31, 38)
    TEXT = (221, 225, 235)
    MUTED = (150, 157, 173)

    def __init__(self, config_width: int, world_width: int, world_height: int, seed: int) -> None:
        self.rect = pygame.Rect(world_width, 0, config_width, world_height)
        font_path = find_ui_font_path()
        self.font = pygame.font.Font(font_path, 19)
        self.small_font = pygame.font.Font(font_path, 17)
        self.title_font = pygame.font.Font(font_path, 25)
        x = world_width + 12
        width = config_width - 24
        self.seed_input = SeedInput(pygame.Rect(x + 48, 34, 110, 25), str(seed))
        self.buttons: list[Button] = [
            Button(
                pygame.Rect(x + 165, 34, width - 165, 25),
                "还原",
                ControlAction("restore_preset"),
            )
        ]

        def add_button_row(
            y: int,
            specs: list[tuple[str, ControlAction]],
            *,
            height: int = 25,
            gap: int = 5,
        ) -> None:
            button_width = (width - gap * (len(specs) - 1)) // len(specs)
            left = x
            for index, (label, action) in enumerate(specs):
                current_width = button_width
                if index == len(specs) - 1:
                    current_width = x + width - left
                self.buttons.append(
                    Button(pygame.Rect(left, y, current_width, height), label, action)
                )
                left += current_width + gap

        add_button_row(
            70,
            [
                ("暂停", ControlAction("pause")),
                ("单步", ControlAction("step")),
                ("重置", ControlAction("reset")),
                ("新种子", ControlAction("new_seed")),
            ],
            height=27,
        )
        add_button_row(
            123,
            [
                ("0.25×", ControlAction("speed", 0.25)),
                ("1×", ControlAction("speed", 1.0)),
                ("2×", ControlAction("speed", 2.0)),
                ("4×", ControlAction("speed", 4.0)),
                ("调试", ControlAction("debug")),
            ],
            height=24,
            gap=4,
        )
        add_button_row(
            175,
            [
                ("无遮挡", ControlAction("scenario", "open")),
                ("绕墙", ControlAction("scenario", "wall")),
                ("双路径", ControlAction("scenario", "double")),
            ],
        )
        add_button_row(
            225,
            [
                ("隐藏", ControlAction("layer", PheromoneLayer.NONE)),
                ("回巢", ControlAction("layer", PheromoneLayer.HOME)),
                ("食物", ControlAction("layer", PheromoneLayer.FOOD)),
                ("叠加", ControlAction("layer", PheromoneLayer.BOTH)),
            ],
            height=24,
        )
        specs = [
            ("蚂蚁上限", "max_ants", 10, 3000, True),
            ("生成率", "spawn_rate", 0, 200, False),
            ("移动速度", "ant_speed", 10, 150, False),
            ("随机转向", "random_turn_rate_degrees", 0, 180, False),
            ("传感距离", "sensor_distance", 4, 40, False),
            ("传感夹角", "sensor_angle_degrees", 5, 85, False),
            ("回巢沉积", "home_deposit_rate", 0, 25, False),
            ("食物沉积", "food_deposit_rate", 0, 30, False),
            ("扩散率", "diffusion_rate", 0, 15, False),
            ("蒸发率", "evaporation_rate", 0, 1, False),
        ]
        self.sliders: list[Slider] = []
        slider_y = 275
        for index, (label, name, minimum, maximum, integer) in enumerate(specs):
            self.sliders.append(
                Slider(
                    pygame.Rect(x, slider_y + index * 27, width, 7),
                    label,
                    name,
                    minimum,
                    maximum,
                    integer,
                )
            )

    def handle_event(self, event: pygame.event.Event) -> list[ControlAction]:
        actions: list[ControlAction] = []
        seed_action = self.seed_input.handle(event)
        if seed_action is not None:
            actions.append(seed_action)
        for button in self.buttons:
            action = button.handle(event)
            if action is not None:
                actions.append(action)
        for slider in self.sliders:
            action = slider.handle(event)
            if action is not None:
                actions.append(action)
        return actions

    def sync_seed(self, seed: int) -> None:
        if not self.seed_input.active:
            self.seed_input.text = str(seed)

    def draw(
        self,
        surface: pygame.Surface,
        simulation: Simulation,
        *,
        paused: bool,
        speed: float,
        layer: PheromoneLayer,
        fps: float,
        debug: bool,
        selected_ant_id: int | None,
        selected_entity: EditableEntityRef | None = None,
        message: str = "",
    ) -> None:
        pygame.draw.rect(surface, self.BACKGROUND, self.rect)
        x = self.rect.x + 12
        surface.blit(self.title_font.render("蚁群觅食演示器", True, self.TEXT), (x, 8))
        surface.blit(self.small_font.render("Seed", True, self.MUTED), (x, 40))
        self.sync_seed(simulation.config.seed)
        self.seed_input.draw(surface, self.small_font)

        for button in self.buttons:
            active = (
                (button.action.kind == "pause" and paused)
                or (
                    button.action.kind == "scenario"
                    and button.action.value == simulation.scenario_name
                )
                or (button.action.kind == "layer" and button.action.value == layer)
                or (button.action.kind == "speed" and button.action.value == speed)
                or (button.action.kind == "debug" and debug)
            )
            label = "继续" if button.action.kind == "pause" and paused else button.label
            original = button.label
            button.label = label
            button.draw(surface, self.small_font, active=active)
            button.label = original

        surface.blit(self.small_font.render("速度与调试", True, self.MUTED), (x, 106))
        surface.blit(self.small_font.render("场景", True, self.MUTED), (x, 156))
        surface.blit(self.small_font.render("信息素图层", True, self.MUTED), (x, 207))
        for slider in self.sliders:
            slider.draw(surface, self.small_font, getattr(simulation.config, slider.field_name))

        summary = simulation.summary()
        stats_y = 535
        stats = [
            f"速度 {speed:g}×   FPS {fps:5.1f}",
            f"时间 {summary['simulation_time']:7.1f}s",
            f"蚂蚁 {summary['ants']}  搜索 {summary['searching']}  返巢 {summary['returning']}",
            f"食物 剩余 {summary['remaining_food']}  携带 {summary['carrying_food']}",
            f"已送达 {summary['delivered_food']}  速率 {summary['delivery_rate']:.2f}/s",
            f"信息素 H {summary['home_pheromone']:.0f}  F {summary['food_pheromone']:.0f}",
            (
                f"调试 {'开' if debug else '关'}  选中 "
                f"{simulation.entity_label(selected_entity) if selected_entity else selected_ant_id or '-'}"
            ),
        ]
        selected = next(
            (ant for ant in simulation.ants if ant.id == selected_ant_id),
            None,
        )
        if selected is not None:
            stats.append(f"状态 {selected.state.value}  位置 {selected.x:.0f},{selected.y:.0f}")
            stats.append(f"预算 H {selected.home_budget:.2f}  F {selected.food_budget:.2f}")
            decision = simulation.last_decisions.get(selected.id)
            if decision is not None:
                values = "/".join(f"{probe.value:.2f}" for probe in decision.probes)
                stats.append(f"探针 L/F/R {values}")
        for index, line in enumerate(stats):
            surface.blit(self.small_font.render(line, True, self.TEXT), (x, stats_y + index * 18))
        if message:
            surface.blit(
                self.small_font.render(message[:40], True, (255, 190, 90)),
                (x, self.rect.bottom - 23),
            )
