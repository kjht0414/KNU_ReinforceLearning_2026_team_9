import gymnasium as gym
import numpy as np
import math

from gymnasium.envs.classic_control.cartpole import (
    CartPoleEnv as BaseCartPoleEnv
)

from typing import Callable


class CartPoleEnv(BaseCartPoleEnv):
    def __init__(self, 
        render_mode=None, 
        reset_hook:Callable[['CartPoleEnv'], None]|None = None
        ):
        super().__init__(render_mode=render_mode)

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