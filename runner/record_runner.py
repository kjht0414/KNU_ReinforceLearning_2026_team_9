import os
import imageio

from .learning_runner import LearningRunner
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .base_runner import BaseCartPoleEnv, BaseAgent


class RecordRunner(LearningRunner):
    def __init__(
        self,
        env: 'BaseCartPoleEnv',
        agent: 'BaseAgent',
        max_episode_steps: int = 500,
        video_dir: str = "./videos",
        record_interval: int = 100
    ):
        super().__init__(env, agent, max_episode_steps)

        if self.env.render_mode != "rgb_array":
            raise ValueError("RecordRunner requires render_mode='rgb_array'")

        self.video_dir = video_dir
        self.record_interval = record_interval

        self.best_reward = -float("inf")

        os.makedirs(video_dir, exist_ok=True)

    def episode_end(self, episode, total_reward):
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
                f"episode_{episode + 1}_reward_{total_reward}.mp4"
            )
    
        path = os.path.join(self.video_dir, filename)
    
        imageio.mimsave(
            path,
            self.frames,
            fps=30,
            macro_block_size=1
        )
    
        print(f"Video saved: {path}")