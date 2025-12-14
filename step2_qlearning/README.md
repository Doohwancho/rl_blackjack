# Step 2: Q-Learning

Q-Learning 알고리즘을 사용하여 블랙잭을 학습하는 에이전트입니다.

## Q-Learning 알고리즘

Q-Learning은 모델 없는(model-free) 강화학습 알고리즘으로, Q-table을 사용하여 각 상태-행동 쌍의 기대 보상을 학습합니다.

### Q-Learning 업데이트 규칙

```
Q(S_t, A_t) ← Q(S_t, A_t) + α[R_{t+1} + γ * max_{a'} Q(S_{t+1}, a') - Q(S_t, A_t)]
```

- **α (alpha)**: 학습률 - 새로운 정보를 얼마나 빠르게 반영할지 결정
- **γ (gamma)**: 할인율 - 미래 보상에 대한 가중치 (보통 0.99)
- **R\_{t+1}**: 즉시 보상
- **max*{a'} Q(S*{t+1}, a')**: 다음 상태에서 최고 Q-value

### ε-greedy 정책

- **탐험 (Exploration)**: 확률 ε로 랜덤 행동 선택
- **활용 (Exploitation)**: 확률 (1-ε)로 Q-table에서 최고 Q-value를 가진 행동 선택
- 학습이 진행되면서 ε을 점진적으로 감소시켜 탐험을 줄이고 활용을 늘림

## 파일 구조

```
step2_qlearning/
├── agents/
│   ├── __init__.py
│   └── qlearning_agent.py    # Q-Learning 에이전트 구현
├── main.py                    # 메인 실행 파일
└── README.md                 # 이 파일
```

## 사용 방법

### 기본 실행

```bash
python main.py
```

### 코드에서 직접 사용

```python
from agents.qlearning_agent import QLearningAgent, train_qlearning_agent, evaluate_qlearning_agent

# 학습
agent, history = train_qlearning_agent(
    num_episodes=10000,
    alpha=0.1,
    gamma=0.99,
    epsilon=0.1,
    epsilon_decay=0.9995,
    epsilon_min=0.01
)

# 평가
stats = evaluate_qlearning_agent(agent, num_episodes=1000)
print(f"승률: {stats['win_rate']:.1f}%")
print(f"평균 보상: {stats['average_reward']:.3f}")
```

## 하이퍼파라미터

- **alpha (학습률)**: 0.1

  - 값이 크면 빠르게 학습하지만 불안정할 수 있음
  - 값이 작으면 안정적이지만 학습이 느림

- **gamma (할인율)**: 0.99

  - 미래 보상에 대한 가중치
  - 1에 가까울수록 장기적인 보상을 중요시함

- **epsilon (탐험률)**: 0.1 (초기값)

  - 랜덤 행동을 선택할 확률
  - 학습 초기에는 높게 설정하여 다양한 상태를 탐험

- **epsilon_decay**: 0.9995

  - 매 에피소드마다 epsilon을 감소시키는 비율
  - 학습이 진행되면서 탐험을 줄이고 학습된 정책을 활용

- **epsilon_min**: 0.01
  - epsilon의 최소값
  - 완전히 탐험을 멈추지 않고 약간의 탐험을 유지

## Q-Learning의 특징

### 장점

- 모델이 필요 없음 (환경의 전이 확률을 알 필요 없음)
- 구현이 간단하고 이해하기 쉬움
- 작은 상태 공간에서 효과적

### 단점

- 상태 공간이 크면 Q-table이 너무 커져서 메모리 문제 발생
- 연속적인 상태 공간에는 직접 적용 불가
- 모든 상태-행동 쌍을 충분히 탐험해야 학습이 잘 됨

## 블랙잭 환경에서의 Q-Learning

블랙잭은 상태 공간이 비교적 작아서 Q-Learning에 적합합니다:

- 상태: (플레이어 카드 합, 딜러 오픈 카드, 유용한 에이스 여부)
- 행동: Stick (0) 또는 Hit (1)
- 총 상태 수: 약 704개 (32 × 11 × 2)

## 예상 결과

랜덤 에이전트와 비교하여 Q-Learning 에이전트는:

- 더 높은 승률 (약 40-45%)
- 더 높은 평균 보상 (약 -0.1 ~ 0.0)
- 학습된 정책으로 일관된 행동

## 다음 단계

- 더 많은 에피소드로 학습하여 성능 향상
- 하이퍼파라미터 튜닝
- Monte Carlo 방법과 비교
- Deep Q-Network (DQN)으로 확장
