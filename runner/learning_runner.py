from .step_limit_runner import StepLimitRunner
from gymnasium.wrappers import TimeLimit
import time

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .base_runner import BaseCartPoleEnv, BaseAgent

class LearningRunner(StepLimitRunner):
    def __init__(
        self, 
        env:'BaseCartPoleEnv', 
        agent:'BaseAgent',
        max_episode_steps:int=500
        ):
        super().__init__(env, agent, True, max_episode_steps)
        self.reward_records=[]

    def episode_end(self, episode, total_reward):
        self.record_print(episode, total_reward)
        return super().episode_end(episode, total_reward)

    def record_print(self, episode, total_reward):
        self.reward_records.append(total_reward)

        if (episode + 1) % 50 == 0:
            avg_reward = sum(self.reward_records[-50:]) / 50

            print(
                f"Episode: {episode + 1:4d} | "
                f"Average Reward: {avg_reward:6.2f} | "
            )