
import gymnasium as gym

from agent.q_learning_agent_exp import QLearningAgent
from cart_pole_runner import CartPoleRunner


if __name__ == "__main__":
    temp_env = gym.make("CartPole-v1")

    agent = QLearningAgent(
        action_space=temp_env.action_space
    )

    temp_env.close()

    runner = CartPoleRunner(agent, render_mode="human")
    rewards = runner.run(episodes=1000)