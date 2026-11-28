
import time
from cart_pole_env import CartPoleEnv
from gymnasium.wrappers import TimeLimit


class CartPoleRunner:
    def __init__(self, agent, render_mode=None):
        self.env = TimeLimit(
            CartPoleEnv(render_mode=render_mode),
            max_episode_steps=500
        )

        self.agent = agent

    def run(self, episodes=1000):
        rewards = []

        for episode in range(episodes):
            state, info = self.env.reset()

            total_reward = 0
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action = self.agent.select_action(state)

                next_state, reward, terminated, truncated, info = (
                    self.env.step(action)
                )

                done = terminated or truncated

                # Q-Learning
                self.agent.learn(
                    state,
                    action,
                    reward,
                    next_state,
                    done
                )

                total_reward += reward
                state = next_state

                if self.env.render_mode == "human":
                    time.sleep(0.02)

            self.agent.decay_epsilon()
            rewards.append(total_reward)

            if (episode + 1) % 50 == 0:
                avg_reward = sum(rewards[-50:]) / 50

                print(
                    f"Episode: {episode + 1:4d} | "
                    f"Average Reward: {avg_reward:6.2f} | "
                    f"Epsilon: {self.agent.epsilon:.3f}"
                )

        self.env.close()

        return rewards
