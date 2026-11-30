from cart_pole_env import CartPoleEnv
from agent.q_learning_agent import QLearningAgent
from runner.record_runner import RecordRunner

episode_cnt = 0
def reset_hook(env: CartPoleEnv, agent:QLearningAgent) -> None:
    global episode_cnt
    episode_cnt+=1
    env.text = f"episode: {episode_cnt}"
    agent.decay_epsilon()

def main():
    env = CartPoleEnv(render_mode='rgb_array')
    agent = QLearningAgent(env.action_space)
    runner = RecordRunner(env, agent, max_episode_steps=500)

    env.reset_hook = lambda env: reset_hook(env, agent)
    
    runner.run_episodes(2000)
    
if __name__ == '__main__':
    main()