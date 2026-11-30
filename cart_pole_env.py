import gymnasium as gym
from gymnasium.error import DependencyNotInstalled
import numpy as np
import math

from gymnasium.envs.classic_control.cartpole import (
    CartPoleEnv as BaseCartPoleEnv
)

from typing import Callable

try:
    import pygame
    from pygame import gfxdraw
    pygame.font.init()
except ImportError as e:
    raise DependencyNotInstalled(
        'pygame is not installed, run `pip install "gymnasium[classic-control]"`'
    ) from e

class CartPoleEnv(BaseCartPoleEnv):
    def __init__(self, 
        render_mode=None, 
        reset_hook:Callable[['CartPoleEnv'], None]|None = None
        ):
        super().__init__(render_mode=render_mode)

        self.font = pygame.font.Font(None, 24)
        self.text = ""

        self.gravity = 9.8
        self.wind_force = 0.0

        self.reset_hook = reset_hook

    def reset(self, *, seed=None, options=None):
        state, info = super().reset(
            seed=seed,
            options=options
        )

        if self.reset_hook is not None:
            self.reset_hook(self)

        return state, info

    def step(self, action):
        assert self.action_space.contains(action)

        x, x_dot, theta, theta_dot = self.state

        # 행동에 바람의 외력을 가산
        force = (
            self.force_mag if action == 1
            else -self.force_mag
        )
        force += self.wind_force

        # 막대 각도 계산
        costheta = math.cos(theta)
        sintheta = math.sin(theta)

        # =================================
        # 막대의 각 가속도 계산
        temp = (
            force + self.polemass_length
            * theta_dot ** 2 * sintheta
        ) / self.total_mass

        thetaacc = (
            self.gravity * sintheta
            - costheta * temp
        ) / (
            self.length * (
                4.0 / 3.0
                - self.masspole * costheta ** 2
                / self.total_mass
            )
        )
        # =================================
        # 카드의 가속도 계산
        xacc = (
            temp
            - self.polemass_length
            * thetaacc * costheta / self.total_mass
        )
        # =================================
        # 시간 간격 tau에 대해 다음 상태로 업데이트
        if self.kinematics_integrator == "euler":
            x += self.tau * x_dot
            x_dot += self.tau * xacc
            theta += self.tau * theta_dot
            theta_dot += self.tau * thetaacc
        else:
            x_dot += self.tau * xacc
            x += self.tau * x_dot
            theta_dot += self.tau * thetaacc
            theta += self.tau * theta_dot
        # =================================
        # 상태 전이
        self.state = (x, x_dot, theta, theta_dot)

        # 종료 조건 검사
        terminated = (
            x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold_radians
            or theta > self.theta_threshold_radians
        )

        # =================================
        # 보상 계산
        reward = 1.0
        # 종료 이후의 step을 막기위한 로직
        if terminated and self.steps_beyond_terminated is None:
            self.steps_beyond_terminated = 0
        elif terminated:
            self.steps_beyond_terminated += 1
            reward = 0.0
        # =================================
        # 렌더링
        if self.render_mode == "human":
            self.render()
        # 리턴
        return (
            np.array(self.state, dtype=np.float32),
            reward,
            terminated,
            False,
            {}
        )

    def render(self):
        if self.render_mode is None:
            assert self.spec is not None
            gym.logger.warn(
                "You are calling render method without specifying any render mode. "
                "You can specify the render_mode at initialization, "
                f'e.g. gym.make("{self.spec.id}", render_mode="rgb_array")'
            )
            return

        if self.screen is None:
            pygame.display.init()
            if self.render_mode == "human":
                self.screen = pygame.display.set_mode(
                    (self.screen_width, self.screen_height)
                )
            else:  # mode == "rgb_array"
                self.screen = pygame.Surface((self.screen_width, self.screen_height))
        if self.clock is None:
            self.clock = pygame.time.Clock()

        world_width = self.x_threshold * 2
        scale = self.screen_width / world_width
        polewidth = 10.0
        polelen = scale * (2 * self.length)
        cartwidth = 50.0
        cartheight = 30.0

        if self.state is None:
            return None

        # ===========================
        # 카드 랜더링
        x = self.state

        self.surf = pygame.Surface((self.screen_width, self.screen_height))
        self.surf.fill((255, 255, 255))

        l, r, t, b = -cartwidth / 2, cartwidth / 2, cartheight / 2, -cartheight / 2
        axleoffset = cartheight / 4.0
        cartx = x[0] * scale + self.screen_width / 2.0  # MIDDLE OF CART
        carty = 100  # TOP OF CART
        cart_coords = [(l, b), (l, t), (r, t), (r, b)]
        cart_coords = [(c[0] + cartx, c[1] + carty) for c in cart_coords]
        gfxdraw.aapolygon(self.surf, cart_coords, (0, 0, 0))
        gfxdraw.filled_polygon(self.surf, cart_coords, (0, 0, 0))
        # ===========================
        # 막대 랜더링
        l, r, t, b = (
            -polewidth / 2,
            polewidth / 2,
            polelen - polewidth / 2,
            -polewidth / 2,
        )

        pole_coords = []
        for coord in [(l, b), (l, t), (r, t), (r, b)]:
            coord = pygame.math.Vector2(coord).rotate_rad(-x[2])
            coord = (coord[0] + cartx, coord[1] + carty + axleoffset)
            pole_coords.append(coord)
        gfxdraw.aapolygon(self.surf, pole_coords, (202, 152, 101))
        gfxdraw.filled_polygon(self.surf, pole_coords, (202, 152, 101))
        # ===========================
        # 축(동그라미) 랜더링
        gfxdraw.aacircle(
            self.surf,
            int(cartx),
            int(carty + axleoffset),
            int(polewidth / 2),
            (129, 132, 203),
        )
        gfxdraw.filled_circle(
            self.surf,
            int(cartx),
            int(carty + axleoffset),
            int(polewidth / 2),
            (129, 132, 203),
        )
        # ===========================
        # 수평선 랜더링
        gfxdraw.hline(self.surf, 0, self.screen_width, carty, (0, 0, 0))
        # ===========================
        self.surf = pygame.transform.flip(self.surf, False, True)
        self.screen.blit(self.surf, (0, 0))
        # ===========================
        if self.text:
            text_surf = self.font.render(self.text, True, (0, 0, 0))
            self.screen.blit(text_surf, (10, 10))
        # ===========================
        if self.render_mode == "human":
            pygame.event.pump()
            self.clock.tick(self.metadata["render_fps"])
            pygame.display.flip()

        elif self.render_mode == "rgb_array":
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2)
            )