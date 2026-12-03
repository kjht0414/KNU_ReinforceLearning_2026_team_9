from .base_pole_pusher import BasePolePusher
import random


class RandomPolePusher(BasePolePusher):
    def __init__(self, eps=0.1, power=(1, 1)):
        super().__init__()
        self.eps = eps
        self.power = power

    def push(self) -> float:
        sign = random.choice([-1, 1])
        return sign * random.uniform(self.power[0], self.power[1])

    def step(self) -> bool:
        return random.random() < self.eps