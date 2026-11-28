from abc import ABC, abstractmethod
from gymnasium.core import ObsType, ActType
from typing import Callable

from cart_pole_env import BaseCartPoleEnv
from agent.base_agent import BaseAgent

class BaseRunner(ABC):
    def __init__(self, 
        env:BaseCartPoleEnv,
        agent:BaseAgent,
        learnable:bool=True,
        episode_end_hook:Callable[[int, int], None]|None=None,
        ):
        self.env = env
        self.agent = agent
        self.learnable = learnable
        self.episode_end_hook = episode_end_hook

    @abstractmethod
    def run(self, episode:int) -> int:
        pass

    def run_episodes(self, episodes:int=1000) -> None:
        for episode in range(episodes):
            total_reward = self.run(episode)
            if self.episode_end_hook is not None:
                self.episode_end_hook(episode, total_reward)