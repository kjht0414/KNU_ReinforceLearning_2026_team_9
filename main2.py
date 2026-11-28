
from cart_pole_env import CartPoleEnv
from agent.dqn_agent import DQNAgent
from runner.record_runner import RecordRunner


def reset_hook(agent: DQNAgent) -> None:
    agent.decay_epsilon()


def main():
    env = CartPoleEnv(render_mode='rgb_array')
    agent = DQNAgent(env.action_space)
    runner = RecordRunner(env, agent, max_episode_steps=500)

    env.reset_hook = lambda x: reset_hook(agent)

    runner.run_episodes(1000)


if __name__ == '__main__':
    main()
