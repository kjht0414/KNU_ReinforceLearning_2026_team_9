import math
import pygame
from pygame import gfxdraw


class Effector:
    def __init__(self, width, height):
        self.surf = pygame.Surface((width, height), pygame.SRCALPHA)
        self.effects = []

    def append(self, effect):
        self.effects.append(effect)

    def render(self, surface=None):
        target = surface if surface is not None else self.surf
        if surface is None:
            self.surf.fill((0, 0, 0, 0))

        next_effects = []
        for effect in self.effects:
            effect.render(target)
            if effect.running:
                next_effects.append(effect)

        self.effects = next_effects
        return target

    def append(self, effect:'Effect'):
        self.effects.append(effect)

    def remove(self, effect:'Effect'):
        self.effects.remove(effect)

class Effect:
    def __init__(self, life=None):
        self.life = life
        self.running = True

    def render(self, surface=None):
        if not self.running:
            return
        if self.life is not None:
            self.life -= 1
            if self.life <= 0:
                self.running = False


class PushEffect(Effect):
    def __init__(
        self,
        x,
        y,
        r,
        rad1,
        rad2,
        color,
        r_grow=0,
        life=None,
        width=2,
        arrow_size=10,
    ):
        super().__init__(life)
        self.x = x
        self.y = y
        self.r = r
        self.r1 = rad1
        self.r2 = rad2
        self.color = color
        self.r_grow = r_grow
        self.width = width
        self.arrow_size = arrow_size

    def render(self, surface=None):
        if not self.running:
            return

        if surface is not None and self.r > 0:
            rect = pygame.Rect(
                int(round(self.x - self.r)),
                int(round(self.y - self.r)),
                int(round(self.r * 2)),
                int(round(self.r * 2)),
            )
            start_angle = min(self.r1, self.r2)
            stop_angle = max(self.r1, self.r2)
            if stop_angle > start_angle and rect.width > 0 and rect.height > 0:
                pygame.draw.arc(
                    surface,
                    self.color,
                    rect,
                    start_angle,
                    stop_angle,
                    self.width,
                )

            # rad2 끝점에 진행 방향 접선으로 화살표 머리 그리기
            end_x = self.x + self.r * math.cos(self.r2)
            end_y = self.y - self.r * math.sin(self.r2)

            direction = 1 if self.r2 >= self.r1 else -1
            tangent_angle = self.r2 + direction * (math.pi / 2)
            tx = math.cos(tangent_angle)
            ty = -math.sin(tangent_angle)
            nx = -ty
            ny = tx

            head_len = self.arrow_size
            head_half_w = self.arrow_size * 0.45
            tip = (end_x, end_y)
            base_x = end_x - tx * head_len
            base_y = end_y - ty * head_len
            left = (base_x + nx * head_half_w, base_y + ny * head_half_w)
            right = (base_x - nx * head_half_w, base_y - ny * head_half_w)

            points = [(int(round(px)), int(round(py))) for px, py in (tip, left, right)]
            gfxdraw.aapolygon(surface, points, self.color)
            gfxdraw.filled_polygon(surface, points, self.color)

        self.r += self.r_grow
        super().render(surface)

