import gymnasium as gym
import numpy as np
import math

from gymnasium.envs.classic_control.cartpole import (
    CartPoleEnv as BaseCartPoleEnv
)


class CartPoleEnv(BaseCartPoleEnv):
    def __init__(self, render_mode=None):
        super().__init__(render_mode=render_mode)

        self.gravity = 9.8
        self.wind_force = 0.0

    def reset(self, *, seed=None, options=None):
        state, info = super().reset(
            seed=seed,
            options=options
        )

        self.gravity = self.np_random.uniform(8.0, 12.0)
        self.wind_force = self.np_random.uniform(-2.0, 2.0)

        print(
            f"Gravity: {self.gravity:.2f}, "
            f"Wind: {self.wind_force:.2f}"
        )

        return state, info

    def step(self, action):
        assert self.action_space.contains(action)

        x, x_dot, theta, theta_dot = self.state

        force = (
            self.force_mag if action == 1
            else -self.force_mag
        )
        force += self.wind_force

        costheta = math.cos(theta)
        sintheta = math.sin(theta)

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

        xacc = (
            temp
            - self.polemass_length
            * thetaacc * costheta / self.total_mass
        )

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

        self.state = (x, x_dot, theta, theta_dot)

        terminated = (
            x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold_radians
            or theta > self.theta_threshold_radians
        )

        reward = 1.0

        if terminated and self.steps_beyond_terminated is None:
            self.steps_beyond_terminated = 0
        elif terminated:
            self.steps_beyond_terminated += 1
            reward = 0.0

        if self.render_mode == "human":
            self.render()

        return (
            np.array(self.state, dtype=np.float32),
            reward,
            terminated,
            False,
            {}
        )