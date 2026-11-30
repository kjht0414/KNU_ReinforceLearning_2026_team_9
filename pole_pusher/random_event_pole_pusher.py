from .base_pole_pusher import BasePolePusher
import random


class RandomEventPolePusher(BasePolePusher):
    def __init__(self, acount=1, max_steps=500, offset=0, power=(1, 1)):
        self.acount = acount
        self.max_steps = max_steps
        self.offset = offset
        super().__init__()

        self.power = power

    def reset(self):
        self.event_time = set(random.sample(range(self.offset, self.max_steps), self.acount))
        self.step_cnt = -1

    def push(self) -> float:
        sign = random.choice([-1, 1])
        return sign * random.uniform(self.power[0], self.power[1])

    def step(self) -> bool:
        self.step_cnt+=1
        return self.step_cnt in self.event_time