from abc import ABC, abstractmethod

class BasePolePusher(ABC):
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        pass

    @abstractmethod
    def push(self) -> float:
        raise NotImplementedError()

    @abstractmethod
    def step(self) -> bool:
        raise NotImplementedError()
    