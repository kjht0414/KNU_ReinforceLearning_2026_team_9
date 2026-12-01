from cart_pole_env import CartPoleEnv
from agent.dqn_agent import DQNAgent
from runner.step_limit_runner import StepLimitRunner
from pole_pusher.random_pole_pusher import RandomPolePusher
from pole_pusher.random_event_pole_pusher import RandomEventPolePusher
from pole_pusher.base_pole_pusher import BasePolePusher
from experiment import build_env, build_runner
from config import EvaluateConfig

import argparse
import os
from tqdm.auto import tqdm
import matplotlib.pyplot as plt

from pathlib import Path
import re
import numpy as np
import matplotlib.pyplot as plt


def save_plot(cfg: EvaluateConfig, runner, model_path=None):
    """
    평가 결과 그래프 생성 및 저장

    runner 기록 형식:
        reward_records:
            List[total_reward]

        feed_records:
            List[total_feed_cnt]

        feed_step_records:
            List[List[(step, feed_pos_x)]]

        push_step_records:
            List[List[(step, push_angle)]]

        step_records:
            List[episode_end_step]
    """

    plot_cfg = cfg.plot

    if not plot_cfg.save_path and not plot_cfg.show:
        return

    # ============================================================
    # 데이터 정리
    # ============================================================

    rewards = [float(x) for x in runner.reward_records]
    feeds = [float(x) for x in runner.feed_records]
    episode_steps = [float(x) for x in runner.step_records]

    # 먹이 위치 기록: step은 제외하고 x 좌표만 추출
    feed_positions = []

    for episode_records in runner.feed_step_records:
        for record in episode_records:
            try:
                _, pos_x = record
                feed_positions.append(float(pos_x))
            except (TypeError, ValueError):
                continue

    # 공격 기록: (episode_index, step, push_angle)
    push_events = []

    for episode_idx, episode_records in enumerate(runner.push_step_records):
        for record in episode_records:
            try:
                step, push_angle = record

                push_events.append(
                    (
                        episode_idx,
                        float(step),
                        float(push_angle),
                    )
                )

            except (TypeError, ValueError):
                continue

    # ============================================================
    # 저장 경로 설정
    # ============================================================

    save_dir = None
    file_prefix = "evaluation"
    file_ext = ".png"

    if plot_cfg.save_path:
        base_path = Path(str(plot_cfg.save_path))

        if base_path.suffix.lower() in {
            ".png", ".jpg", ".jpeg", ".svg", ".pdf"
        }:
            save_dir = base_path.parent
            file_prefix = base_path.stem
            file_ext = base_path.suffix
        else:
            save_dir = base_path

        save_dir.mkdir(parents=True, exist_ok=True)

    if model_path:
        model_name = Path(str(model_path).replace("\\", "/")).stem
        model_name = re.sub(r"[^a-zA-Z0-9가-힣_-]", "_", model_name)
    else:
        model_name = "model"

    figures = []

    def register_figure(fig, name):
        figures.append((fig, name))

    # ============================================================
    # 1. Reward distribution
    # ============================================================

    if rewards:
        fig, ax = plt.subplots(figsize=(9, 5))

        ax.hist(
            rewards,
            bins="auto",
            edgecolor="black",
            alpha=0.75,
        )

        ax.axvline(
            np.mean(rewards),
            color="red",
            linestyle="--",
            label=f"Mean: {np.mean(rewards):.2f}",
        )

        ax.axvline(
            np.median(rewards),
            color="blue",
            linestyle=":",
            label=f"Median: {np.median(rewards):.2f}",
        )

        ax.set_title("Reward Distribution")
        ax.set_xlabel("Total Reward")
        ax.set_ylabel("Episode Count")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        register_figure(fig, "reward_distribution")

    # ============================================================
    # 2. Feed count distribution
    # ============================================================

    if feeds:
        fig, ax = plt.subplots(figsize=(9, 5))

        min_feed = int(min(feeds))
        max_feed = int(max(feeds))

        bins = np.arange(
            min_feed - 0.5,
            max_feed + 1.5,
            1,
        )

        ax.hist(
            feeds,
            bins=bins,
            edgecolor="black",
            alpha=0.75,
        )

        ax.axvline(
            np.mean(feeds),
            color="red",
            linestyle="--",
            label=f"Mean: {np.mean(feeds):.2f}",
        )

        ax.set_title("Feed Count Distribution")
        ax.set_xlabel("Total Feed Count")
        ax.set_ylabel("Episode Count")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        register_figure(fig, "feed_distribution")

    # ============================================================
    # 3. Feed position distribution
    # ============================================================

    if feed_positions:
        fig, ax = plt.subplots(figsize=(9, 5))

        ax.hist(
            feed_positions,
            bins="auto",
            edgecolor="black",
            alpha=0.75,
        )

        ax.axvline(
            np.mean(feed_positions),
            color="red",
            linestyle="--",
            label=f"Mean X: {np.mean(feed_positions):.3f}",
        )

        ax.set_title("Feed Position Distribution")
        ax.set_xlabel("Feed Position X")
        ax.set_ylabel("Feed Count")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        register_figure(fig, "feed_position_distribution")

    # ============================================================
    # 4. Survival rate + push timing
    # ============================================================

    if episode_steps or push_events:

        fig, ax_survival = plt.subplots(figsize=(11, 6))

        max_step = max(
            episode_steps + [event[1] for event in push_events],
            default=1,
        )

        # --------------------------------------------------------
        # Survival rate
        # --------------------------------------------------------

        if episode_steps:
            time_steps = np.arange(
                0,
                int(np.ceil(max_step)) + 1,
            )

            survival_rates = [
                np.mean(
                    np.array(episode_steps) >= step
                ) * 100
                for step in time_steps
            ]

            ax_survival.step(
                time_steps,
                survival_rates,
                where="post",
                linewidth=2,
                label="Survival Rate",
            )

            ax_survival.set_ylim(0, 105)

        ax_survival.set_xlabel("Environment Step")
        ax_survival.set_ylabel("Survival Rate (%)")
        ax_survival.set_title("Survival Rate and Push Timing")
        ax_survival.grid(alpha=0.3)

        # --------------------------------------------------------
        # Push timing histogram
        # --------------------------------------------------------

        ax_push = ax_survival.twinx()

        push_steps = [
            event[1]
            for event in push_events
        ]

        if push_steps:
            bin_count = min(
                30,
                max(5, int(np.sqrt(len(push_steps)) * 2)),
            )

            bin_edges = np.linspace(
                0,
                max(max_step, 1),
                bin_count + 1,
            )

            ax_push.hist(
                push_steps,
                bins=bin_edges,
                alpha=0.3,
                edgecolor="black",
                label="Push Events",
            )

        ax_push.set_ylabel("Push Event Count")

        # 두 축의 범례 통합
        handles1, labels1 = ax_survival.get_legend_handles_labels()
        handles2, labels2 = ax_push.get_legend_handles_labels()

        if handles1 or handles2:
            ax_survival.legend(
                handles1 + handles2,
                labels1 + labels2,
                loc="upper right",
            )

        fig.tight_layout()

        register_figure(fig, "survival_and_push_timing")

    # ============================================================
    # 5. Push timing vs remaining survival steps
    # ============================================================

    # 공격이 발생한 이후 에피소드 종료까지 버틴 step 수
    push_times = []
    remaining_steps = []
    push_angles = []

    for episode_idx, push_step, push_angle in push_events:

        # 공격 기록과 생존 기록의 에피소드 인덱스가 일치해야 함
        if episode_idx >= len(episode_steps):
            continue

        end_step = episode_steps[episode_idx]
        remaining = end_step - push_step

        if remaining < 0:
            continue

        push_times.append(push_step)
        remaining_steps.append(remaining)
        push_angles.append(push_angle)

    if push_times:
        fig, ax = plt.subplots(figsize=(10, 6))

        scatter = ax.scatter(
            push_times,
            remaining_steps,
            c=push_angles,
            cmap="coolwarm",
            alpha=0.75,
            s=40,
        )

        fig.colorbar(
            scatter,
            ax=ax,
            label="Push Angle / Displacement (rad)",
        )

        ax.set_title("Push Timing vs Remaining Survival Steps")
        ax.set_xlabel("Push Step")
        ax.set_ylabel("Remaining Steps After Push")
        ax.grid(alpha=0.3)

        register_figure(fig, "push_survival_scatter")

    # ============================================================
    # 그래프 저장 및 출력
    # ============================================================

    if not figures:
        print("저장할 평가 데이터가 없습니다.")
        return

    for fig, name in figures:
        if save_dir is not None:
            save_path = save_dir / (
                f"{file_prefix}_{model_name}_{name}{file_ext}"
            )

            fig.savefig(
                save_path,
                dpi=160,
                bbox_inches="tight",
            )

            print(f"그래프 저장: {save_path}")

    if plot_cfg.show:
        plt.show()

    for fig, _ in figures:
        plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description="YAML 설정 파일 기반 DQN 평가 실행")
    parser.add_argument("config", type=str, help="평가 설정 YAML 파일 경로")
    args = parser.parse_args()
    
    cfg = EvaluateConfig.from_yaml(args.config)
    print(cfg.summary())

    # ===== 환경 / 에이전트 / 실행기 =====
    env = build_env(cfg)
    agent = DQNAgent(
        env.action_space,
        batch_size=1,
        buffer_size=0,
        epsilon=0,
    )
    runner = build_runner(cfg, env, agent)

    # ===== 훅: counting =====
    episode_cnt = 0
    
    def reset_hook(_env):
        nonlocal episode_cnt
        episode_cnt += 1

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

    # ===== 실행 =====
    with tqdm(
        total=len(cfg.models),
        desc="모델 평가",
        position=0,
        unit="model"
        ) as q_bar:
        for model_path in cfg.models:
            model_name = os.path.basename(model_path)
            q_bar.set_postfix(model=model_name)

            q_bar.write(f"모델 가중치 불러오기 {model_path}")
            agent.load(model_path)

            q_bar.write(f"실험 시작: {cfg.episodes} 에피소드, 실행기={cfg.runner.type}")
            with tqdm(
                total=cfg.episodes,
                desc="에피소드 평가",
                unit="episode",
                leave=False,
                ) as p_bar:
                for i in range(cfg.episodes):
                    total_reward = runner.run(i)
                    runner.episode_end(i, total_reward)
                    
                    p_bar.set_postfix(
                        reward=f"{total_reward:.1f}"
                    )
                    p_bar.update()

            q_bar.write("실험 완료")
            q_bar.update()

            # ===== 플롯 =====
            save_plot(cfg, runner, model_path)
            runner.reset_records()

if __name__ == '__main__':
    main()