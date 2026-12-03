"""
실험 설정을 YAML 파일에서 로드하여 타입이 보장된 dataclass 로 제공합니다.

새 필드를 추가할 때:
  1. 해당 섹션의 dataclass 에 기본값과 함께 필드를 추가한다.
  2. YAML 에 해당 키를 적는다 (없으면 기본값 사용).
  → _from_dict 가 알려지지 않은 키는 무시하므로 하위 호환성이 유지됩니다.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
import yaml
import os


# ───────────────────────── helpers ─────────────────────────

def _from_dict(cls, data: dict[str, Any] | None):
    """dataclass 인스턴스를 dict 로부터 생성. 알 수 없는 키는 무시한다."""
    if data is None:
        return cls()
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in known})


# ───────────────────────── 환경 ────────────────────────────

@dataclass
class PusherConfig:
    type: str | None = None        # "random" | None (사용 안 함)
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.params is None:
            self.params = {}


@dataclass
class EnvConfig:
    survive_reward: float = 1.0
    food_reward: float = 10.0
    food_size: float = 0.05
    food_edge: float = 0.2
    gravity: float = 9.8
    wind_force: float = 0.0
    pusher: PusherConfig = field(default_factory=PusherConfig)


# ───────────────────────── 에이전트 ────────────────────────

@dataclass
class AgentConfig:
    learning_rate: float = 1e-3
    discount_factor: float = 0.99
    epsilon: float = 1.0
    epsilon_decay: float = 0.99
    epsilon_min: float = 0.01
    buffer_size: int = 50_000
    batch_size: int = 64
    min_buffer_size: int = 1_000
    target_update_freq: int = 500


# ───────────────────────── 실행기 ──────────────────────────

@dataclass
class RunnerConfig:
    # "learning" | "record"  (향후 타입 추가 가능)
    type: str = "record"
    max_episode_steps: int = 500
    video_dir: str = "./videos"
    record_interval: int = 100


# ───────────────────────── 모델 저장/로드 ──────────────────

@dataclass
class ModelConfig:
    save_path: str | None = None   # None 이면 저장하지 않음
    load_path: str | None = None   # None 이면 처음부터 학습


# ───────────────────────── 플롯 ────────────────────────────

@dataclass
class PlotConfig:
    save_path: str | None = None   # None 이면 이미지 저장 안함
    show: bool = False             # True 면 화면에 띄움


# ───────────────────────── 최상위 설정 ─────────────────────

@dataclass
class ExperimentConfig:
    environment: EnvConfig = field(default_factory=EnvConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    runner: RunnerConfig = field(default_factory=RunnerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    plot: PlotConfig = field(default_factory=PlotConfig)
    episodes: int = 1000
    main_path: str = None

    # ── 팩토리 ──

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        """YAML 파일을 읽어 ExperimentConfig 를 생성한다."""
        with open(path, "r", encoding="utf-8") as f:
            raw: dict = yaml.safe_load(f) or {}

        raw_env = raw.get("environment") or {}
        env_cfg = _from_dict(
            EnvConfig, {k: v for k, v in raw_env.items() if k != "pusher"}
        )
        env_cfg.pusher = _from_dict(PusherConfig, raw_env.get("pusher"))

        exp_config = cls(
            environment=env_cfg,
            agent=_from_dict(AgentConfig, raw.get("agent")),
            runner=_from_dict(RunnerConfig, raw.get("runner")),
            model=_from_dict(ModelConfig, raw.get("model")),
            plot=_from_dict(PlotConfig, raw.get("plot")),
            episodes=raw.get("episodes", 1000),
            main_path=raw.get("main_path")
        )

        clean_join = lambda *paths: os.path.normpath(os.path.join(*paths))
        if exp_config.main_path is not None:
            if exp_config.runner.type == 'record' and not os.path.isabs(exp_config.runner.video_dir):
                exp_config.runner.video_dir = clean_join(exp_config.main_path, exp_config.runner.video_dir)
            if exp_config.model.save_path is not None and not os.path.isabs(exp_config.model.save_path):
                exp_config.model.save_path = clean_join(exp_config.main_path, exp_config.model.save_path)
            if exp_config.model.load_path is not None and not os.path.isabs(exp_config.model.load_path):
                exp_config.model.load_path = clean_join(exp_config.main_path, exp_config.model.load_path)
            if exp_config.plot.save_path is not None and not os.path.isabs(exp_config.plot.save_path):
                exp_config.plot.save_path = clean_join(exp_config.main_path, exp_config.plot.save_path)

        return exp_config

    def summary(self) -> str:
        """사람이 읽기 좋은 설정 요약 문자열."""
        lines = [
            "=== Experiment Config ===",
            f"  episodes       : {self.episodes}",
            f"  env.pusher     : {self.environment.pusher.type or '(none)'}",
            f"  runner.type    : {self.runner.type}",
            f"  model.load     : {self.model.load_path or '(none)'}",
            f"  model.save     : {self.model.save_path or '(none)'}",
            f"  plot.save      : {self.plot.save_path or '(none)'}",
            f"  plot.show      : {self.plot.show}",
            "=========================",
        ]
        return "\n".join(lines)
