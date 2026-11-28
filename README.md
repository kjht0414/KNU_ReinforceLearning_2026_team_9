# KNU 강화학습 팀 9 — CartPole Agent

공주대학교 강화학습 수업 팀 프로젝트입니다.  
`CartPole-v1` 환경 위에서 **Q-Learning** 과 **DQN** 에이전트를 직접 구현하고,  
실험 실행·기록을 위한 Runner 계층도 함께 설계했습니다.

---

## 📁 프로젝트 구조

```
KNU_reinforce_team9/
├── cart_pole_env.py          # 커스텀 CartPole 환경
├── main.py                   # Q-Learning 실행 엔트리포인트
├── main2.py                  # DQN 실행 엔트리포인트
├── requirements.txt
├── agent/
│   ├── base_agent.py         # 에이전트 추상 기반 클래스
│   ├── q_learning_agent.py   # Q-Learning 에이전트
│   └── dqn_agent.py          # DQN 에이전트
├── runner/
│   ├── base_runner.py        # 실험 실행 추상 기반 클래스
│   ├── step_limit_runner.py  # 스텝 수 제한 실행기 (구현체)
│   ├── learning_runner.py    # 학습용 실행기
│   └── record_runner.py      # 학습 과정 영상 기록 실행기
└── videos/                   # 저장된 에피소드 영상
```

---

## 환경 — `CartPoleEnv`

Gymnasium의 기본 `CartPoleEnv`를 상속하여 확장한 커스텀 환경입니다.

| 상태 변수  | 설명 |
|-----------|------|
| `x` | 카트 위치 |
| `x_dot` | 카트 속도 |
| `theta` | 막대 각도 |
| `theta_dot` | 막대 각속도 |

| 행동 | 설명 |
|------|------|
| `0` | 카트 왼쪽 힘 |
| `1` | 카트 오른쪽 힘 |

**추가 기능**

- `wind_force` : 외풍(수평 외력)을 주입할 수 있습니다.
- `reset_hook` : 에피소드 리셋 시점에 호출되는 콜백. ε-decay 등 에이전트 로직 연결에 활용합니다.

---

## 에이전트

### `BaseAgent`

모든 에이전트가 구현해야 하는 추상 기반 클래스입니다.

---

### `QLearningAgent`

테이블 기반 **Q-Learning** 알고리즘을 사용하는 에이전트입니다.  
연속적인 상태 공간을 이산화(discretize)하여 Q-table에 저장합니다.

**이산화 (Discretization)**  
4차원 연속 상태를 `[6, 6, 12, 12]` 구간의 격자로 변환합니다.  
→ Q-table 크기: `6 × 6 × 12 × 12 × 2`

**Q-Learning 업데이트 규칙**

$$Q(s, a) \leftarrow Q(s, a) + \alpha \bigl[r + \gamma \max_{a'} Q(s', a') - Q(s, a)\bigr]$$

---

### `DQNAgent`

신경망을 이용한 **Deep Q-Network (DQN)** 에이전트입니다.

**핵심 구성 요소**

| 클래스 | 역할 |
|--------|------|
| `QNetwork` | 상태(4차원) → 행동별 Q값 출력하는 2층 MLP |
| `ReplayBuffer` | `(s, a, r, s', done)` 경험 저장 및 무작위 샘플링 |
| `DQNAgent` | 온라인 네트워크 + 타깃 네트워크로 학습 수행 |

**네트워크 구조**

```
Linear(4→128) → ReLU → Linear(128→128) → ReLU → Linear(128→2)
```

**학습 흐름**
1. 경험을 `ReplayBuffer`에 저장
2. 버퍼가 `min_buffer_size` 이상 쌓이면 미니배치 샘플링
3. 타깃 네트워크로 TD 타깃 계산: `r + γ * max_a' Q_target(s', a')`
4. Smooth L1 Loss (Huber Loss)로 온라인 네트워크 역전파
5. `target_update_freq` 스텝마다 타깃 네트워크 동기화

---

## Runner

### `BaseRunner`

모든 실행기의 추상 기반 클래스입니다.

```python
class BaseRunner(ABC):
    def run(self, episode: int) -> int: ...        # 에피소드 1회 실행 (추상)
    def run_episodes(self, episodes: int): ...     # 여러 에피소드 반복 실행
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

## 🔗 클래스 계층 구조

```
BaseAgent (ABC)
├── QLearningAgent       ← Q-Table + ε-greedy
└── DQNAgent             ← QNetwork + ReplayBuffer + Target Network

BaseRunner (ABC)
└── StepLimitRunner      ← TimeLimit 래퍼 적용
    └── LearningRunner   ← 보상 기록 & 콘솔 출력
        └── RecordRunner ← 에피소드 영상 저장 (imageio)
```

---

## 의존성

| 패키지 | 용도 |
|--------|------|
| `gymnasium[classic-control]` | CartPole 환경 |
| `numpy` | 배열 연산, Q-테이블 |
| `torch` | DQN 신경망 학습 |
| `imageio` / `imageio-ffmpeg` | 에피소드 영상 저장 |

---

(이 문서는 AI로 작성되었음)