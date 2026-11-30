from cart_pole_env import CartPoleEnv
from agent.q_learning_agent import QLearningAgent
from runner.record_runner import RecordRunner

episode_cnt = 0
def reset_hook(agent:QLearningAgent) -> None:
    global episode_cnt
    episode_cnt+=1
    agent.decay_epsilon()

def text_render(env: CartPoleEnv):
    global episode_cnt
    return env.font.render(f"episode: {episode_cnt}\nfood: {env.feed_cnt}", True, (0, 0, 0))

def main():
    env = CartPoleEnv(render_mode='rgb_array', survive_reward=1.0, food_reward=5.0)
    agent = QLearningAgent(env.action_space)
    runner = RecordRunner(env, agent, max_episode_steps=500)

    env.reset_hook = lambda env: reset_hook(agent)
    env.text_render = text_render
    
    runner.run_episodes(2000)
    
if __name__ == '__main__':
    main()