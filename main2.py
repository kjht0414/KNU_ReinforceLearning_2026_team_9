
from cart_pole_env import CartPoleEnv
from agent.dqn_agent import DQNAgent
from runner.record_runner import RecordRunner

episode_cnt = 0
def reset_hook(env: CartPoleEnv, agent:DQNAgent) -> None:
    global episode_cnt
    episode_cnt+=1
    env.text = f"episode: {episode_cnt}"
    agent.decay_epsilon()


def main():
    env = CartPoleEnv(render_mode='rgb_array')
    agent = DQNAgent(env.action_space)
    runner = RecordRunner(env, agent, max_episode_steps=500)

    env.reset_hook = lambda env: reset_hook(env)

    runner.run_episodes(1000)


if __name__ == '__main__':
    main()
