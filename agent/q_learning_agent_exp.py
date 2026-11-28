
import numpy as np


class QLearningAgent:
    def __init__(
        self,
        action_space,
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.05
    ):
        self.action_space = action_space

        self.lr = learning_rate
        self.gamma = discount_factor

        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        # 상태별 구간 수
        self.bins = [6, 6, 12, 12]

        # 상태 범위
        self.state_bounds = [
            (-2.4, 2.4),                 # Cart Position
            (-3.0, 3.0),                 # Cart Velocity
            (-0.2095, 0.2095),           # Pole Angle
            (-3.5, 3.5)                  # Pole Angular Velocity
        ]

        # Q-table 초기화
        self.q_table = np.zeros(
            (*self.bins, action_space.n)
        )

    def discretize(self, state):
        indexes = []

        for value, (low, high), bins in zip(
            state,
            self.state_bounds,
            self.bins
        ):
            value = np.clip(value, low, high)

            edges = np.linspace(
                low, high, bins + 1
            )[1:-1]

            index = np.digitize(value, edges)

            indexes.append(index)

        return tuple(indexes)

    def select_action(self, state):
        state_idx = self.discretize(state)

        # Exploration
        if np.random.random() < self.epsilon:
            return self.action_space.sample()

        # Exploitation
        return int(np.argmax(self.q_table[state_idx]))

    def learn(self, state, action, reward, next_state, done):
        state_idx = self.discretize(state)
        next_state_idx = self.discretize(next_state)

        current_q = self.q_table[state_idx][action]

        if done:
            target = reward
        else:
            target = (
                reward
                + self.gamma
                * np.max(self.q_table[next_state_idx])
            )

        # Q-Learning Update
        self.q_table[state_idx][action] += (
            self.lr * (target - current_q)
        )

    def decay_epsilon(self):
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )
