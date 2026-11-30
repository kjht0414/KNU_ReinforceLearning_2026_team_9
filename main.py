
from cart_pole_env import CartPoleEnv
from agent.dqn_agent import DQNAgent
from runner.record_runner import RecordRunner

episode_cnt = 0
def reset_hook(agent:DQNAgent) -> None:
    global episode_cnt
    episode_cnt+=1
    agent.decay_epsilon()

def text_render(env: CartPoleEnv):
    global episode_cnt
    return env.font.render(
        f'''
        episode: {episode_cnt}\n
        rewards: {env.reward_cnt}\n
        food: {env.feed_cnt}\n
        ''', 
        True, 
        (0, 0, 0))

def main():
    env = CartPoleEnv(render_mode='rgb_array', survive_reward=1.0, food_reward=5.0)
    agent = DQNAgent(env.action_space)
    runner = RecordRunner(env, agent, max_episode_steps=500)

    env.reset_hook = lambda env: reset_hook(agent)
    env.text_render = text_render

    runner.run_episodes(1000)


if __name__ == '__main__':
    main()
