from .step_limit_runner import StepLimitRunner

import os
import imageio

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .base_runner import BaseAgent
    from cart_pole_env import CartPoleEnv

class EvalRunner(StepLimitRunner):
    def __init__(
        self, 
        env:'CartPoleEnv', 
        agent:'BaseAgent',
        max_episode_steps:int=500,
        video_dir: str = "./videos",
        record_interval: int = 100
        ):
        super().__init__(env, agent, False, max_episode_steps)

        if self.env.render_mode != "rgb_array":
            raise ValueError("RecordRunner requires render_mode='rgb_array'")

        self.video_dir = video_dir
        self.record_interval = record_interval

        self.best_reward = -float("inf")

        os.makedirs(video_dir, exist_ok=True)

        self.reward_records=[]
        self.step_records=[]
        self.feed_records=[]
        self.feed_step_records=[]
        self.push_step_records=[]

    def reset_records(self):
        self.reward_records.clear()
        self.step_records.clear()
        self.feed_records.clear()
        self.feed_step_records.clear()
        self.push_step_records.clear()

    def episode_end(self, episode, total_reward):
        self.reward_records.append(total_reward)
        self.step_records.append(self.env.env.step_cnt)
        self.feed_records.append(self.env.env.feed_cnt)
        self.feed_step_records.append(self.env.env.feed_records)
        self.push_step_records.append(self.env.env.push_records)

        self.record_video(episode, total_reward)

        return super().episode_end(episode, total_reward)

    def record_video(self, episode, total_reward):
        is_best = total_reward > self.best_reward
        is_interval = (episode + 1) % self.record_interval == 0

        if is_best:
            self.best_reward = total_reward

        if is_best or is_interval:
            self.save_video(episode, total_reward, is_best)

    def save_video(self, episode, total_reward, is_best):
        if is_best:
            filename = "best.mp4"
        else:
            filename = (
                f"episode_{episode + 1}.mp4"
            )
    
        path = os.path.join(self.video_dir, filename)
    
        imageio.mimsave(
            path,
            self.frames,
            fps=30,
            macro_block_size=1
        )