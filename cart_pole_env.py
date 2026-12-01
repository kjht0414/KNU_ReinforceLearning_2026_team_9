import gymnasium as gym
from gymnasium import spaces
from gymnasium.error import DependencyNotInstalled
from gymnasium.envs.classic_control import utils
import numpy as np
import math

from pole_pusher.base_pole_pusher import BasePolePusher
from effector import Effector, PushEffect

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
        survive_reward:float = 1.0,
        food_reward:float = 10.0,
        reset_hook:Callable[['CartPoleEnv'], None]|None = None,
        text_render:Callable[['CartPoleEnv'], 'pygame.Surface']|None = None,
        pusher:BasePolePusher|None = None
        ):
        super().__init__(render_mode=render_mode)

        self.theta_threshold_radians = 72 * 2 * math.pi / 360
        high = np.array(
            [
                self.x_threshold * 2,
                np.inf,
                self.theta_threshold_radians * 2,
                np.inf,
                self.x_threshold * 2,
            ],
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

        self.font = pygame.font.Font(None, 24)
        self.text_render = text_render

        self.survive_reward = survive_reward
        self.food_reward = food_reward
        self.food_pos = 0
        self.food_size = 0.05
        self.food_edge = 0.2

        self.step_cnt = 0
        self.reward_cnt = 0
        self.feed_cnt = 0
        self.feed_records = []

        self.world_width = self.x_threshold * 2
        self.scale = self.screen_width / self.world_width
        self.cartwidth = 50.0

        self.gravity = 9.8
        self.wind_force = 0.0

        self.reset_hook = reset_hook
        self.pusher = pusher
        self.push_cnt = 0
        self.push_records = []

        self.effector = Effector(self.screen_width, self.screen_height)

    def reset_food(self) -> int:
        # 먹이와의 변위
        self.food_pos = None
        while self.food_pos is None or abs(dist) <= self.food_size + self.cartwidth / self.scale:
            self.food_pos = np.random.uniform(-self.x_threshold + self.food_edge, self.x_threshold - self.food_edge)
            dist = self.food_pos - self.state[0]
        return dist

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ):
        super().reset(seed=seed)
        # Note that if you use custom reset bounds, it may lead to out-of-bound
        # state/observations.
        low, high = utils.maybe_parse_reset_bounds(
            options,
            -0.05,
            0.05,  # default low
        )  # default high
        self.state = self.np_random.uniform(low=low, high=high, size=(5,))

        self.state[4] = self.reset_food()
        self.step_cnt = 0
        self.feed_cnt = 0
        self.feed_records = []
        self.reward_cnt = 0

        self.steps_beyond_terminated = None

        if self.render_mode == "human":
            self.render()

        if self.reset_hook is not None:
            self.reset_hook(self)

        if self.pusher is not None:
            self.pusher.reset()
            self.push_cnt = 0
            self.push_records = []
        self.effector.effects.clear()
        
        return np.array(self.state, dtype=np.float32), {}

    def step(self, action):
        assert self.action_space.contains(action)

        self.step_cnt += 1
        x, x_dot, theta, theta_dot, food_dist = self.state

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

        # 막대 치는 판정
        if self.pusher is not None and self.pusher.step():
            push = self.pusher.push()
            theta_dot += push

            self.push_cnt += 1
            self.push_records.append((self.step_cnt, push))

            if self.render_mode is not None:
                axle_x = x * self.scale + self.screen_width / 2.0
                axle_y = self.screen_height - (100 + 30.0 / 4.0)
                pole_len = self.scale * (2 * self.length) + 4
                rad1 = math.pi / 2 - theta
                delta = math.copysign(max(abs(push) * 0.5, 0.25), push)
                rad2 = rad1 - delta
                self.effector.append(PushEffect(
                    axle_x,
                    axle_y,
                    pole_len,
                    rad1,
                    rad2,
                    (0, 0, 255),
                    r_grow=0.2,
                    life=20,
                ))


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
        # 먹이와의 충돌
        collision = False
        food_dist = self.food_pos - x
        if abs(food_dist) <= self.food_size + self.cartwidth / 2 / self.scale:
            # 충돌
            collision = True
            self.feed_cnt += 1
            self.feed_records.append((self.step_cnt, self.food_pos))
            food_dist = self.reset_food()
        # =================================
        # 상태 전이
        self.state = (x, x_dot, theta, theta_dot, food_dist)

        # 종료 조건 검사
        terminated = (
            x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold_radians
            or theta > self.theta_threshold_radians
        )

        # =================================
        # 보상 계산
        reward = self.survive_reward
        if collision:
            reward += self.food_reward
        # 종료 이후의 step을 막기위한 로직
        if terminated and self.steps_beyond_terminated is None:
            self.steps_beyond_terminated = 0
        elif terminated:
            self.steps_beyond_terminated += 1
            reward = 0.0
        
        self.reward_cnt += reward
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

        world_width = self.world_width
        scale = self.scale
        polewidth = 10.0
        polelen = scale * (2 * self.length)
        cartwidth = self.cartwidth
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
        # 먹이 랜더링
        food_x = self.food_pos * scale + self.screen_width / 2.0
        gfxdraw.aacircle(self.surf, int(food_x), int(carty), int(self.food_size * scale), (255, 0, 0))
        gfxdraw.filled_circle(self.surf, int(food_x), int(carty), int(self.food_size * scale), (255, 0, 0))
        # ===========================
        self.surf = pygame.transform.flip(self.surf, False, True)
        self.screen.blit(self.surf, (0, 0))
        self.effector.render(self.screen)
        # ===========================
        # 텍스트 렌더링
        if self.text_render is not None:
            text_surf = self.text_render(self)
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