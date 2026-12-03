from .base_runner import BaseRunner
from gymnasium.wrappers import TimeLimit
from gymnasium.core import RenderFrame
import time

from typing import TYPE_CHECKING, Callable
if TYPE_CHECKING:
    from .base_runner import BaseCartPoleEnv, BaseAgent

class StepLimitRunner(BaseRunner):
    def __init__(
        self, 
        env:'BaseCartPoleEnv', 
        agent:'BaseAgent',
        learnable:bool=True, 
        max_episode_steps:int=500,
        step_hook:Callable[['BaseRunner'], None]|None=None,
        ):
        super().__init__(env, agent, learnable)
        self.env = TimeLimit(self.env, max_episode_steps=max_episode_steps)
        self.step_hook = step_hook
        self.frames = []

    def run(self, episode:int) -> int:
        state, info = self.env.reset()

        self.frames = []

        total_reward = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action = self.agent.select_action(state)

            next_state, reward, terminated, truncated, info = (
                self.env.step(action)
            )

            done = terminated or truncated

            if self.learnable:
                self.agent.learn(
                    state,
                    action,
                    reward,
                    next_state,
                    done
                )

            total_reward += reward
            state = next_state
            
            if self.env.render_mode == "rgb_array":
                self.frames.append(self.env.render())
            elif self.env.render_mode == "rgb_array_list":
                self.frames.extend(self.env.render())

            if self.step_hook is not None:
                self.step_hook(self)

        return total_reward