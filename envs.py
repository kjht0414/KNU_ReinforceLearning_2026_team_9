from __future__ import annotations

import math
from typing import Any

import numpy as np
from gymnasium import logger
from gymnasium.envs.classic_control.cartpole import CartPoleEnv
from gymnasium.wrappers import TimeLimit


# [추가] 지원하는 바람 모드 목록
WIND_MODES = ("none", "constant", "gaussian", "periodic")
# [추가] 모드별로 허용되는 추가 인자와 기본값 (여기에 없는 인자는 set_wind에서 TypeError)
_WIND_KWARGS = {
    "none": {},
    "constant": {},
    "gaussian": {"std": 1.0},
    "periodic": {"period": 100.0, "phase": 0.0},
}


class CustomCartPoleEnv(CartPoleEnv):
    # [추가] reset_perturbations()에서 되돌릴 기본 중력값 (원본 CartPole-v1과 동일)
    DEFAULT_GRAVITY = 9.8

    def __init__(self, render_mode: str | None = None, wind_seed: int | None = None, **kwargs: Any):
        super().__init__(render_mode=render_mode, **kwargs)
        # [추가] 바람 전용 RNG. 초기 상태용 self.np_random과 분리해서 에피소드 길이가 달라도
        #        초기 상태 시드가 바람 샘플링 때문에 밀리지 않게 함
        self._wind_rng = np.random.default_rng(wind_seed)
        # [추가] 에피소드 안에서의 스텝 번호 (periodic 바람의 시간 변수 t)
        self._episode_step = 0
        # [추가] 직전 step()에서 실제로 가해진 바람 힘 (로깅용)
        self.last_wind_force = 0.0
        # [추가] 중력과 바람을 기본값(외란 없음)으로 초기화
        self.reset_perturbations()

    # [추가] 바람 RNG를 다시 시드 (실험마다 바람 시퀀스를 고정할 때 사용)
    def seed_wind(self, seed: int | None) -> None:
        self._wind_rng = np.random.default_rng(seed)

    # [추가] 중력 가속도 변경. step() 물리식의 self.gravity에 바로 반영됨
    def set_gravity(self, gravity: float) -> None:
        gravity = float(gravity)
        if not math.isfinite(gravity) or gravity <= 0.0:
            raise ValueError(f"gravity must be a finite positive number, got {gravity}")
        self.gravity = gravity

    # [추가] 바람 설정. 모드 이름, 세기, 모드별 인자를 검증한 뒤 저장만 하고
    #        실제 힘은 매 스텝 _compute_wind_force()에서 계산함
    def set_wind(self, mode: str, strength: float = 0.0, **kwargs: Any) -> None:
        if mode not in WIND_MODES:
            raise ValueError(f"wind mode must be one of {WIND_MODES}, got {mode!r}")
        unknown = set(kwargs) - set(_WIND_KWARGS[mode])
        if unknown:
            raise TypeError(f"unexpected kwargs for wind mode {mode!r}: {sorted(unknown)}")
        strength = float(strength)
        if not math.isfinite(strength):
            raise ValueError(f"wind strength must be finite, got {strength}")
        params = {**_WIND_KWARGS[mode], **{k: float(v) for k, v in kwargs.items()}}
        if mode == "gaussian" and params["std"] < 0.0:
            raise ValueError(f"std must be >= 0, got {params['std']}")
        if mode == "periodic" and params["period"] <= 0.0:
            raise ValueError(f"period must be > 0, got {params['period']}")
        self.wind_mode = mode
        self.wind_strength = 0.0 if mode == "none" else strength
        self.wind_params = params

    # [추가] 모든 외란 제거: 중력은 기본값, 바람은 none (바람 RNG 상태는 유지)
    def reset_perturbations(self) -> None:
        self.gravity = self.DEFAULT_GRAVITY
        self.set_wind("none")

    # [추가] 현재 물리 상태를 dict로 반환 (CSV 로깅용)
    def get_current_config(self) -> dict:
        return {
            "gravity": self.gravity,
            "wind_mode": self.wind_mode,
            "wind_strength": self.wind_strength,
            **{f"wind_{k}": v for k, v in self.wind_params.items()},
            "last_wind_force": self.last_wind_force,
            "force_mag": self.force_mag,
            "masscart": self.masscart,
            "masspole": self.masspole,
            "length": self.length,
            "tau": self.tau,
        }

    # [추가] 이번 스텝에 카트에 가해질 수평 바람 힘(N) 계산. +는 +x 방향
    #        constant: 고정값 / gaussian: N(strength, std²) / periodic: strength·sin(2πt/period + phase)
    def _compute_wind_force(self) -> float:
        mode = self.wind_mode
        if mode == "none":
            return 0.0
        if mode == "constant":
            return self.wind_strength
        if mode == "gaussian":
            return float(self._wind_rng.normal(self.wind_strength, self.wind_params["std"]))
        t = self._episode_step
        p = self.wind_params
        return self.wind_strength * math.sin(2.0 * math.pi * t / p["period"] + p["phase"])

    # [추가] reset 재정의: 에피소드 스텝 카운터와 바람 로그만 초기화하고 나머지는 원본 reset에 위임
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self._episode_step = 0
        self.last_wind_force = 0.0
        return super().reset(seed=seed, options=options)

    def step(self, action):
        assert self.action_space.contains(action), f"{action!r} ({type(action)}) invalid"
        assert self.state is not None, "Call reset before using step method."
        x, x_dot, theta, theta_dot = self.state

        # [수정] 원본은 force = ±force_mag 한 줄. 행동이 내는 힘에 바람 힘을 더해 총 외력으로 사용
        #        이 force가 아래 temp를 거쳐 thetaacc(막대 각가속도)와 xacc(카트 가속도)에 함께 반영됨
        action_force = self.force_mag if action == 1 else -self.force_mag
        wind_force = self._compute_wind_force()
        force = action_force + wind_force

        costheta = np.cos(theta)
        sintheta = np.sin(theta)
        temp = (force + self.polemass_length * np.square(theta_dot) * sintheta) / self.total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * np.square(costheta) / self.total_mass)
        )
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass

        if self.kinematics_integrator == "euler":
            x = x + self.tau * x_dot
            x_dot = x_dot + self.tau * xacc
            theta = theta + self.tau * theta_dot
            theta_dot = theta_dot + self.tau * thetaacc
        else:
            x_dot = x_dot + self.tau * xacc
            x = x + self.tau * x_dot
            theta_dot = theta_dot + self.tau * thetaacc
            theta = theta + self.tau * theta_dot

        self.state = np.array((x, x_dot, theta, theta_dot), dtype=np.float64)
        # [추가] periodic 바람의 시간 변수 증가, 이번 스텝의 바람 힘 기록
        self._episode_step += 1
        self.last_wind_force = wind_force

        terminated = bool(
            x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold_radians
            or theta > self.theta_threshold_radians
        )

        # [수정] 원본은 self._sutton_barto_reward를 직접 참조. 이 속성이 없는 구버전(0.29 등)에서도
        #        같은 reward가 나오도록 getattr로 읽고 없으면 False로 처리
        sutton_barto = getattr(self, "_sutton_barto_reward", False)
        if not terminated:
            reward = 0.0 if sutton_barto else 1.0
        elif self.steps_beyond_terminated is None:
            self.steps_beyond_terminated = 0
            reward = -1.0 if sutton_barto else 1.0
        else:
            if self.steps_beyond_terminated == 0:
                logger.warn(
                    "You are calling 'step()' even though this environment has already returned "
                    "terminated = True. You should always call 'reset()' once you receive "
                    "'terminated = True' -- any further steps are undefined behavior."
                )
            self.steps_beyond_terminated += 1
            reward = -1.0 if sutton_barto else 0.0

        if self.render_mode == "human":
            self.render()

        # [수정] 원본은 빈 dict({}) 반환. 이번 스텝의 바람 힘과 중력을 info에 담아 로깅에 사용
        info = {"wind_force": wind_force, "gravity": self.gravity}
        return np.array(self.state, dtype=np.float32), reward, terminated, False, info


# [추가] CustomCartPoleEnv를 TimeLimit(기본 500스텝)으로 감싸 CartPole-v1과 같은 에피소드 길이 제한 적용
#        외란 메서드는 env.unwrapped.set_wind(...)처럼 unwrapped를 거쳐 호출할 것
def make_env(
    wind_seed: int | None = None,
    max_episode_steps: int = 500,
    render_mode: str | None = None,
) -> TimeLimit:
    env = CustomCartPoleEnv(render_mode=render_mode, wind_seed=wind_seed)
    return TimeLimit(env, max_episode_steps=max_episode_steps)


# [추가] 물리식 검증용 자체 점검. python envs.py로 실행
def _self_check(n_steps: int = 300, seed: int = 0) -> None:
    # (1) 외란이 없으면 원본 CartPoleEnv와 궤적·reward·terminated가 같아야 함
    custom = CustomCartPoleEnv()
    ref = CartPoleEnv()
    rng = np.random.default_rng(seed)
    obs_c, _ = custom.reset(seed=seed)
    obs_r, _ = ref.reset(seed=seed)
    assert np.allclose(obs_c, obs_r)
    for _ in range(n_steps):
        a = int(rng.integers(2))
        obs_c, r_c, term_c, _, _ = custom.step(a)
        obs_r, r_r, term_r, _, _ = ref.step(a)
        assert np.allclose(obs_c, obs_r, rtol=1e-6, atol=1e-7), (obs_c, obs_r)
        assert r_c == r_r and term_c == term_r
        if term_c:
            obs_c, _ = custom.reset(seed=seed)
            obs_r, _ = ref.reset(seed=seed)
    print("[1] no-perturbation trajectory matches CartPoleEnv exactly")

    # (2) +x 바람은 카트 속도를 키우고 막대 각속도를 줄여야 함 (temp 항의 부호)
    base = CustomCartPoleEnv()
    windy = CustomCartPoleEnv()
    windy.set_wind("constant", 3.0)
    for e in (base, windy):
        e.reset(seed=seed)
        e.state = np.zeros(4)
    base.step(1)
    windy.step(1)
    base.step(1)
    windy.step(1)
    assert windy.state[1] > base.state[1] and windy.state[3] < base.state[3]
    print("[2] +x wind increases cart velocity and decreases pole angular velocity")

    # (3) 중력이 크면 기울어진 막대의 각속도가 커지고, reset_perturbations로 기본값 복구
    heavy = CustomCartPoleEnv()
    heavy.set_gravity(CustomCartPoleEnv.DEFAULT_GRAVITY * 1.5)
    light = CustomCartPoleEnv()
    for e in (heavy, light):
        e.reset(seed=seed)
        e.state = np.array([0.0, 0.0, 0.05, 0.0])
        e.step(0)
        e.step(0)
    assert abs(heavy.state[3]) > abs(light.state[3])
    heavy.reset_perturbations()
    assert heavy.get_current_config()["gravity"] == CustomCartPoleEnv.DEFAULT_GRAVITY
    print("[3] gravity change alters dynamics; reset_perturbations restores defaults")

    # (4) 같은 wind_seed면 gaussian 바람 시퀀스가 동일해야 함
    g1, g2 = CustomCartPoleEnv(wind_seed=7), CustomCartPoleEnv(wind_seed=7)
    for e in (g1, g2):
        e.set_wind("gaussian", 0.0, std=2.0)
    seq1 = [g1._compute_wind_force() for _ in range(5)]
    seq2 = [g2._compute_wind_force() for _ in range(5)]
    assert seq1 == seq2
    print("[4] gaussian wind is reproducible with the same wind_seed")


if __name__ == "__main__":
    _self_check()
