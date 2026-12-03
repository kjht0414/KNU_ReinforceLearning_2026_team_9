# KNU 강화학습 팀 9 — CartPole Agent

공주대학교 강화학습 수업 팀 프로젝트입니다.  
커스텀 `CartPoleEnv` 환경(먹이 수집 및 외풍 지원) 위에서 **DQN** 에이전트를 직접 구현하고,  
실험 실행·기록을 위한 Runner 계층도 함께 설계했습니다.

---

## 📁 프로젝트 구조

```
KNU_ReinforceLearning_2026_team_9/
├── cart_pole_env.py              # 커스텀 CartPole 환경 (먹이, 외풍, 막대 타격, 이펙트)
├── effector.py                   # 시각 이펙트 시스템 (Effector, PushEffect)
├── experiment.py                 # YAML 설정 기반 실험 실행 및 결과 기록 엔트리포인트
├── experiment_config.example.yml # 실험 설정 YAML 예시
├── main.py                       # DQN 학습 및 영상 기록 기본 실행 엔트리포인트
├── requirements.txt
├── agent/
│   ├── base_agent.py             # 에이전트 추상 기반 클래스
│   └── dqn_agent.py              # DQN 에이전트
├── config/
│   ├── __init__.py
│   └── experiment_config.py      # YAML 실험 설정 dataclass 로더
├── exp_configs/
│   └── experiment_test.yml       # 테스트 실험 설정 파일
├── pole_pusher/
│   ├── base_pole_pusher.py       # 막대 외란(타격) 추상 기반 클래스
│   ├── random_pole_pusher.py     # 매 스텝 확률적 막대 타격기
│   └── random_event_pole_pusher.py # 에피소드 내 지정 횟수 무작위 시점 타격기
└── runner/
    ├── base_runner.py            # 실험 실행 추상 기반 클래스
    ├── step_limit_runner.py      # 스텝 수 제한 실행기 (구현체)
    ├── learning_runner.py        # 학습용 실행기
    └── record_runner.py          # 학습 과정 영상 기록 실행기
```
---

## 환경 — `CartPoleEnv`

Gymnasium의 기본 `CartPoleEnv`를 상속하여 확장한 커스텀 환경입니다.  
기존 4차원 상태에 **먹이와의 변위(`food_dist`)**를 추가한 5차원 상태 공간을 사용하며, 막대 허용 각도(`theta_threshold_radians`)를 **72°**로 확장했습니다.

| 상태 변수 | 설명 |
|-----------|------|
| `x` | 카트 위치 |
| `x_dot` | 카트 속도 |
| `theta` | 막대 각도 (허용 범위 ±72°) |
| `theta_dot` | 막대 각속도 |
| `food_dist` | 먹이 위치와 카트 위치의 변위 (`food_pos - x`) |

| 행동 | 설명 |
|------|------|
| `0` | 카트 왼쪽 힘 (`-force_mag`) |
| `1` | 카트 오른쪽 힘 (`+force_mag`) |

**환경 세부 규칙**

- **먹이 생성 위치 조건 (`reset_food`)**
  - 생성 구간: 트랙 양 끝 가장자리에서 `food_edge` (`0.2`)만큼 안쪽인 `[-x_threshold + food_edge, x_threshold - food_edge]` 범위에서 균등 무작위 생성됩니다.
  - 최소 이격 거리: 생성 시점 카트 위치 `x`와의 거리 `|food_pos - x|`가 `food_size + cartwidth / scale` (`0.05 + 50.0 / scale`) 이하이면 카트와 겹치거나 너무 가깝다고 판단하여, 이를 초과할 때까지 위치를 다시 뽑습니다.
- **먹이 충돌 조건 (`step`)**
  - 스텝 갱신 후 먹이와 카트 중심 간 거리 `|food_pos - x|`가 카트 반폭과 먹이 반지름의 합인 `food_size + (cartwidth / 2) / scale` 이하가 되면 충돌로 판정합니다.
  - 충돌 시 `feed_cnt`가 1 증가하고 `food_reward`가 추가 지급되며, 즉시 `reset_food()`를 호출해 새 먹이를 생성하고 `food_dist`를 갱신합니다.
- **막대 각도 허용 범위 확장 (`±72°`)**
  - 먹이를 수집하려면 카트가 막대를 기울였다가 되받아치며 좌우로 적극적으로 움직여 위치를 바꿔야 합니다.
  - 기본 각도 제한 그대로는 이처럼 이동을 위해 좌우로 흔드는 움직임만으로도 에피소드가 조기 종료되기 쉬우므로, `theta_threshold_radians`를 `72°` (`72 * 2 * pi / 360`)로 넓혀 이동의 여유를 확보했습니다.

**보상 및 추가 기능**

- `survive_reward` (기본 `1.0`) : 매 스텝 생존 시 지급되는 보상
- `food_reward` (기본 `10.0`, `main.py`에서는 `5.0`) : 카트가 먹이(빨간 원)와 충돌 시 추가로 지급되는 보상. 충돌 시 `feed_cnt`가 증가하고 먹이가 새 위치에 재배치됩니다.
- `wind_force` (기본 `0.0`) : 외풍(수평 외력)을 주입할 수 있습니다.
- `pusher` (`BasePolePusher | None`) : 에피소드 진행 중 막대 각속도(`theta_dot`)에 순간 충격을 가하는 외란 객체입니다. 타격 시 `Effector`가 막대 축 위치에서 호(arc)와 화살표(`PushEffect`)를 화면에 시각화합니다.
  - `RandomPolePusher(eps, power)` : 매 스텝 `eps` 확률로 무작위 방향(`±`) 타격
  - `RandomEventPolePusher(acount, max_steps, offset, power)` : 에피소드 내 `offset ~ max_steps` 구간에서 무작위로 `acount`회 시점을 골라 타격
- `reset_hook` : 에피소드 리셋 시점에 호출되는 콜백. `ε-decay` 등 에이전트 로직 연결에 활용합니다.
- `text_render` : 화면 좌상단에 오버레이할 `pygame.Surface`를 반환하는 콜백 (`episode`, `reward_cnt`, `feed_cnt` 표시 등).

---

## 에이전트

### `BaseAgent`

모든 에이전트가 구현해야 하는 추상 기반 클래스입니다.

---

### `DQNAgent`

신경망을 이용한 **Deep Q-Network (DQN)** 에이전트입니다.

**핵심 구성 요소**

| 클래스 | 역할 |
|--------|------|
| `QNetwork` | 상태(기본 5차원) → 행동별 Q값 출력하는 MLP |
| `ReplayBuffer` | `(s, a, r, s', done)` 경험 저장 및 무작위 샘플링 |
| `DQNAgent` | 온라인 네트워크 + 타깃 네트워크로 학습 및 모델 저장/로드 수행 |

**네트워크 구조**

```
Linear(5→128) → ReLU → Linear(128→128) → ReLU → Linear(128→2)
```

**학습 흐름**
1. 경험을 `ReplayBuffer`(최대 `50,000`)에 저장
2. 버퍼가 `min_buffer_size`(`1,000`) 이상 쌓이면 미니배치(`batch_size=64`) 샘플링
3. 타깃 네트워크로 TD 타깃 계산: `r + γ * max_a' Q_target(s', a') * (1 - done)`
4. Smooth L1 Loss (Huber Loss) 및 Gradient Clipping(`10.0`)으로 온라인 네트워크 역전파 (`Adam`, `lr=1e-3`)
5. `target_update_freq`(`500`) 스텝마다 타깃 네트워크 동기화
6. `decay_epsilon()`으로 ε-greedy 탐험 비율 감소 (`1.0 → 0.01`, `decay=0.99`), `save()`/`load()`로 가중치 저장·불러오기 지원

---

## Runner

### `BaseRunner`

모든 실행기의 추상 기반 클래스입니다.

```python
class BaseRunner(ABC):
    def run(self, episode: int) -> int: ...        # 에피소드 1회 실행 (추상)
    def run_episodes(self, episodes: int = 1000): ...  # 여러 에피소드 반복 실행
```

`episode_end_hook(episode, total_reward)` 콜백을 등록하면  
에피소드 종료 시마다 원하는 로직(로깅, 녹화 등)을 실행할 수 있습니다.

---

### `StepLimitRunner`

`BaseRunner`의 기본 구현체입니다.  
Gymnasium의 `TimeLimit` 래퍼를 적용하여 에피소드당 최대 스텝 수를 제한합니다.

- **`max_episode_steps`** (기본 `500`): 에피소드 최대 스텝 수
- **`step_hook`**: 매 스텝 종료 후 호출되는 콜백 (프레임 캡처 등에 활용)
- `learnable=False` 로 설정하면 `agent.learn()` 을 호출하지 않아 평가 전용으로 사용 가능

---

### `LearningRunner`

`StepLimitRunner`를 상속한 **학습 전용** 실행기입니다.

- 에피소드 보상을 `reward_records` 리스트에 누적합니다.
- 매 **50 에피소드**마다 최근 50회 평균 보상을 콘솔에 출력합니다.

```
Episode:   50 | Average Reward:  38.42 |
Episode:  100 | Average Reward: 112.08 |
```

---

### `RecordRunner`

`LearningRunner`를 상속한 **학습 과정 영상 기록** 실행기입니다.  
환경의 `render_mode='rgb_array'` 가 필수입니다.

**영상 저장 조건**

| 조건 | 파일명 |
|------|--------|
| 역대 최고 보상 갱신 | `best.mp4` (덮어쓰기) |
| `record_interval` 에피소드마다 | `episode_{n}_reward_{r}.mp4` |

**주요 파라미터**

| 파라미터 | 기본값 | 설명 |
|----------|--------|------|
| `video_dir` | `./videos` | 영상 저장 경로 |
| `record_interval` | `100` | 주기적 영상 저장 간격 (에피소드 수) |

---

## 실험 실행 (`experiment.py`)

YAML 설정 파일을 커맨드라인 인자로 받아 환경·에이전트·실행기를 구성하고 학습 결과(영상, 최고 모델 가중치, 보상 그래프)를 기록합니다.

```bash
python experiment.py experiment_config.example.yml
```

- **`config/experiment_config.py`**: `EnvConfig`(`PusherConfig` 포함), `AgentConfig`, `RunnerConfig`, `ModelConfig`, `PlotConfig`를 `ExperimentConfig.from_yaml()`로 파싱합니다.
- **모델 저장/로드**: 최고 보상 갱신 시 `model.save_path`에 가중치를 저장하고(`null`이면 미저장), `model.load_path`가 존재하면 불러와 이어서 학습합니다.
- **플롯 기록**: 학습 종료 후 `plot.save_path`에 에피소드별 보상과 50-에피소드 이동 평균 그래프를 저장하며, `plot.show: true`로 화면 출력 여부를 제어합니다.

---

## 🔗 클래스 계층 구조

```
BaseAgent (ABC)
└── DQNAgent                    ← QNetwork + ReplayBuffer + Target Network

BaseRunner (ABC)
└── StepLimitRunner             ← TimeLimit 래퍼 적용
    └── LearningRunner          ← 보상 기록 & 콘솔 출력
        └── RecordRunner        ← 에피소드 영상 저장 (imageio, 30 fps)

BasePolePusher (ABC)
├── RandomPolePusher            ← 스텝별 확률적 막대 타격
└── RandomEventPolePusher       ← 에피소드 내 지정 횟수 시점 타격

Effect
└── PushEffect                  ← 막대 타격 방향 호 + 화살표 시각화
```

---

## 의존성

| 패키지 | 용도 |
|--------|------|
| `gymnasium[classic-control]` | CartPole 환경 |
| `numpy` | 상태/배치 배열 연산 |
| `torch` | DQN 신경망 학습 |
| `imageio` / `imageio-ffmpeg` | 에피소드 영상 저장 |
| `pyyaml` | 실험 설정 YAML 파싱 |
| `matplotlib` | 학습 보상 그래프 저장 및 출력 |

---

(이 문서는 AI로 작성되었음)