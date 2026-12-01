from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, List
import yaml
import os

from .experiment_config import _from_dict, EnvConfig, RunnerConfig, PlotConfig, PusherConfig

@dataclass
class EvaluateConfig:
    environment: EnvConfig = field(default_factory=EnvConfig)
    runner: RunnerConfig = field(default_factory=RunnerConfig)
    models: List[str] = field(default_factory=list)
    plot: PlotConfig = field(default_factory=PlotConfig)
    episodes: int = 1000

    # ── 팩토리 ──

    @classmethod
    def from_yaml(cls, path: str | Path) -> EvaluateConfig:
        """YAML 파일을 읽어 EvaluateConfig 를 생성한다."""
        with open(path, "r", encoding="utf-8") as f:
            raw: dict = yaml.safe_load(f) or {}

        raw_env = raw.get("environment") or {}
        env_cfg = _from_dict(
            EnvConfig, {k: v for k, v in raw_env.items() if k != "pusher"}
        )
        env_cfg.pusher = _from_dict(PusherConfig, raw_env.get("pusher"))

        model_paths = raw.get("load_paths") or []

        eval_config = cls(
            environment=env_cfg,
            runner=_from_dict(RunnerConfig, raw.get("runner")),
            models=model_paths,
            plot=_from_dict(PlotConfig, raw.get("plot")),
            episodes=raw.get("episodes", 1000),
        )

        return eval_config

    def summary(self) -> str:
        """사람이 읽기 좋은 설정 요약 문자열."""
        lines = [
            "=== Experiment Config ===",
            f"  episodes       : {self.episodes}",
            f"  env.pusher     : {self.environment.pusher.type or '(none)'}",
            f"  runner.type    : {self.runner.type}",
            f"  plot.save      : {self.plot.save_path or '(none)'}",
            f"  plot.show      : {self.plot.show}",
            f"  model_path_list",
        ] + [f"   - {self.models[i]}" for i in range(len(self.models))] \
          + ["=========================",]
        
        
        return "\n".join(lines)