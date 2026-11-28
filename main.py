from cart_pole_env import CartPoleEnv
from agent.q_learning_agent import QLearningAgent
from runner.record_runner import RecordRunner

def reset_hook(agent:QLearningAgent) -> None:
    agent.decay_epsilon()

def main():
    env = CartPoleEnv(render_mode='rgb_array')
    agent = QLearningAgent(env.action_space)
    runner = RecordRunner(env, agent, max_episode_steps=500)

    env.reset_hook = lambda x: reset_hook(agent)
    
    runner.run_episodes(2000)
    
if __name__ == '__main__':
    main()