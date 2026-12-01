"""
YAML 설정 파일을 받아 DQN 실험을 실행하고 결과를 기록합니다.

사용법:
    python experiment.py <config.yml>
"""

import argparse
import os

from config.experiment_config import ExperimentConfig, PusherConfig
from cart_pole_env import CartPoleEnv
from pole_pusher.base_pole_pusher import BasePolePusher
from pole_pusher.random_pole_pusher import RandomPolePusher
from pole_pusher.random_event_pole_pusher import RandomEventPolePusher
from agent.dqn_agent import DQNAgent
from runner.learning_runner import LearningRunner
from runner.record_runner import RecordRunner
from runner.eval_runner import EvalRunner


PUSHER_REGISTRY: dict[str, type[BasePolePusher]] = {
    "random": RandomPolePusher,
    "random_event": RandomEventPolePusher,
}


def build_pusher(cfg: PusherConfig | None) -> BasePolePusher | None:
    """설정에 따라 PolePusher 를 생성한다."""
    if cfg is None or cfg.type is None:
        return None

    pusher_cls = PUSHER_REGISTRY.get(cfg.type)
    if pusher_cls is None:
        raise ValueError(f"지원하지 않는 pusher 타입: {cfg.type}")
    
    return pusher_cls(**cfg.params)


def build_env(cfg: ExperimentConfig) -> CartPoleEnv:
    """설정에 따라 CartPoleEnv 를 생성한다."""
    render_mode = "rgb_array"
    env = CartPoleEnv(
        render_mode=render_mode,
        survive_reward=cfg.environment.survive_reward,
        food_reward=cfg.environment.food_reward,
        pusher=build_pusher(cfg.environment.pusher),
    )
    env.food_size = cfg.environment.food_size
    env.food_edge = cfg.environment.food_edge
    env.gravity = cfg.environment.gravity
    env.wind_force = cfg.environment.wind_force
    return env


def build_agent(cfg: ExperimentConfig, env: CartPoleEnv) -> DQNAgent:
    """설정에 따라 DQNAgent 를 생성하고, 모델을 불러온다(경로가 있으면)."""
    agent = DQNAgent(
        env.action_space,
        learning_rate=cfg.agent.learning_rate,
        discount_factor=cfg.agent.discount_factor,
        epsilon=cfg.agent.epsilon,
        epsilon_decay=cfg.agent.epsilon_decay,
        epsilon_min=cfg.agent.epsilon_min,
        buffer_size=cfg.agent.buffer_size,
        batch_size=cfg.agent.batch_size,
        min_buffer_size=cfg.agent.min_buffer_size,
        target_update_freq=cfg.agent.target_update_freq,
    )

    if cfg.model.load_path and os.path.isfile(cfg.model.load_path):
        agent.load(cfg.model.load_path)
        print(f"모델 불러옴: {cfg.model.load_path}")

    return agent


def build_runner(cfg: ExperimentConfig, env: CartPoleEnv, agent: DQNAgent):
    """설정에 따라 Runner 를 생성한다."""
    runner_type = cfg.runner.type

    if runner_type == "record":
        return RecordRunner(
            env,
            agent,
            max_episode_steps=cfg.runner.max_episode_steps,
            video_dir=cfg.runner.video_dir,
            record_interval=cfg.runner.record_interval,
        )

    if runner_type == "learning":
        return LearningRunner(
            env,
            agent,
            max_episode_steps=cfg.runner.max_episode_steps,
        )

    if runner_type == "eval":
        return EvalRunner(
            env,
            agent,
            max_episode_steps=cfg.runner.max_episode_steps,
            video_dir=cfg.runner.video_dir,
            record_interval=cfg.runner.record_interval,
        )


    raise ValueError(f"지원하지 않는 실행기 타입: {runner_type}")


def save_plot(cfg: ExperimentConfig, rewards: list[float], title:str|None=None) -> None:
    """보상 추이 그래프를 이미지로 저장하거나 화면에 띄운다."""
    if not cfg.plot.save_path and not cfg.plot.show:
        return

    try:
        import matplotlib
        if not cfg.plot.show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib 가 설치되어 있지 않습니다. 플롯을 건너뜁니다.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    # 에피소드별 보상 (반투명)
    ax.plot(rewards, alpha=0.3, color="steelblue", label="Episode Reward")

    # 이동 평균
    window = 50
    if len(rewards) >= window:
        moving_avg = []
        for i in range(len(rewards)):
            start = max(0, i - window + 1)
            chunk = rewards[start : i + 1]
            moving_avg.append(sum(chunk) / len(chunk))
        ax.plot(moving_avg, color="darkorange", label=f"{window}-Episode Moving Avg")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    if title is None:
        ax.set_title("Training Reward")
    else:
        ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if cfg.plot.save_path:
        plot_dir = os.path.dirname(cfg.plot.save_path)
        if plot_dir:
            os.makedirs(plot_dir, exist_ok=True)
        fig.savefig(cfg.plot.save_path, dpi=150, bbox_inches="tight")
        print(f"플롯 저장 -> {cfg.plot.save_path}")

    if cfg.plot.show:
        plt.show()
    else:
        plt.close(fig)


# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="YAML 설정 파일 기반 DQN 실험 실행")
    parser.add_argument("config", type=str, help="실험 설정 YAML 파일 경로")
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    print(cfg.summary())

    # ===== 환경 / 에이전트 / 실행기 =====
    env = build_env(cfg)
    agent = build_agent(cfg, env)
    runner = build_runner(cfg, env, agent)

    # ===== 훅: ε-decay =====
    episode_cnt = 0

    def reset_hook(_env):
        nonlocal episode_cnt
        episode_cnt += 1
        agent.decay_epsilon()

    env.reset_hook = reset_hook

    # ===== 훅: 화면 텍스트 (렌더링 모드일 때만) =====
    if env.render_mode is not None:
        def text_render(env_instance):
            return env_instance.font.render(
                f"ep: {episode_cnt}  reward: {env_instance.reward_cnt:.0f}"
                f"  food: {env_instance.feed_cnt}",
                True,
                (0, 0, 0),
            )
        env.text_render = text_render

    # ===== 훅: 최고 모델 저장 =====
    if cfg.model.save_path:
        save_dir = os.path.dirname(cfg.model.save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        best_reward = -float("inf")

        def save_hook(episode, total_reward):
            nonlocal best_reward
            if total_reward > best_reward:
                best_reward = total_reward
                agent.save(cfg.model.save_path)
                print(
                    f"최고 모델 저장 (ep {episode + 1}, "
                    f"reward: {total_reward:.1f}) -> {cfg.model.save_path}"
                )

        runner.episode_end_hook = save_hook

    # ===== 실행 =====
    print(f"실험 시작: {cfg.episodes} 에피소드, 실행기={cfg.runner.type}")
    runner.run_episodes(cfg.episodes)
    print("실험 완료")

    # ===== 플롯 =====
    save_plot(cfg, runner.reward_records)


if __name__ == "__main__":
    main()
