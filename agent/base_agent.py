
from abc import ABC, abstractmethod
from gymnasium.core import ObsType, ActType
from gymnasium.spaces import Space

class BaseAgent(ABC):
    def __init__(self, action_space:Space):
        self.action_space = action_space

    @abstractmethod
    def select_action(self, state:ObsType) -> ActType:
        pass

    @abstractmethod
    def learn(
        self,
        state:ObsType,
        action:ActType,
        reward:float,
        next_state:ObsType,
        terminated:bool
    ):
        pass