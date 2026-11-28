
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from base_agent import BaseAgent


class QNetwork(nn.Module):
    """상태(4차원)를 입력받아 각 행동의 Q값을 출력하는 MLP"""

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    """경험 (s, a, r, s', done)을 저장하고 무작위로 샘플링하는 버퍼"""

    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32)
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent(BaseAgent):
    def __init__(
        self,
        action_space,
        state_dim=4,
        learning_rate=1e-3,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_decay=0.99,
        epsilon_min=0.01,
        buffer_size=50_000,
        batch_size=64,
        min_buffer_size=1_000,
        target_update_freq=500,
        hidden_dim=128,
        device=None
    ):
        super().__init__(action_space)

        self.state_dim = state_dim
        self.action_dim = action_space.n

        self.gamma = discount_factor
        self.batch_size = batch_size
        self.min_buffer_size = min_buffer_size
        self.target_update_freq = target_update_freq

        # Epsilon-greedy 탐험 파라미터 (에피소드마다 decay_epsilon 호출)
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # 온라인 네트워크 / 타깃 네트워크
        self.q_net = QNetwork(
            state_dim, self.action_dim, hidden_dim
        ).to(self.device)
        self.target_net = QNetwork(
            state_dim, self.action_dim, hidden_dim
        ).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(
            self.q_net.parameters(), lr=learning_rate
        )

        self.memory = ReplayBuffer(buffer_size)
        self.learn_step = 0

    def select_action(self, state):
        # Exploration
        if np.random.random() < self.epsilon:
            return self.action_space.sample()

        # Exploitation
        state_t = torch.as_tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.q_net(state_t)

        return int(q_values.argmax(dim=1).item())

    def learn(self, state, action, reward, next_state, done):
        # 1) 경험 저장
        self.memory.push(state, action, reward, next_state, done)

        # 2) 버퍼가 충분히 쌓이기 전에는 학습하지 않음
        if len(self.memory) < self.min_buffer_size:
            return

        # 3) 미니배치 샘플링
        states, actions, rewards, next_states, dones = (
            self.memory.sample(self.batch_size)
        )

        states = torch.as_tensor(states, device=self.device)
        actions = torch.as_tensor(actions, device=self.device)
        rewards = torch.as_tensor(rewards, device=self.device)
        next_states = torch.as_tensor(next_states, device=self.device)
        dones = torch.as_tensor(dones, device=self.device)

        # 4) 현재 Q(s, a)
        current_q = self.q_net(states).gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)

        # 5) 타깃: r + γ * max_a' Q_target(s', a')  (종료 시 r)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(dim=1).values
            target = rewards + self.gamma * next_q * (1.0 - dones)

        # 6) 손실 계산 및 역전파
        loss = F.smooth_l1_loss(current_q, target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)
        self.optimizer.step()

        # 7) 일정 스텝마다 타깃 네트워크 동기화
        self.learn_step += 1
        if self.learn_step % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

    def decay_epsilon(self):
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    def save(self, path):
        torch.save(self.q_net.state_dict(), path)

    def load(self, path):
        self.q_net.load_state_dict(
            torch.load(path, map_location=self.device)
        )
        self.target_net.load_state_dict(self.q_net.state_dict())
