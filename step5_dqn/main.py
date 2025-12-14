"""
블랙잭 강화학습 프로젝트 - 메인 실행 파일
단계 5: DQN (Deep Q-Network) 구현 및 학습
"""

from agents.dqn_agent import DQNAgent, train_dqn_agent, evaluate_dqn_agent
import gymnasium as gym


def main():
    """메인 실행 함수"""
    print("=" * 60)
    print("블랙잭 강화학습 프로젝트 - 단계 5: DQN (Deep Q-Network)")
    print("=" * 60)
    
    # 환경 정보 확인
    print("\n[1] 환경 정보 확인")
    print("-" * 60)
    env = gym.make("Blackjack-v1")
    print(f"환경 이름: {env.spec.id}")
    print(f"관찰 공간: {env.observation_space}")
    print(f"행동 공간: {env.action_space}")
    print(f"  - 0: Stick (멈춤)")
    print(f"  - 1: Hit (카드 받기)")
    env.close()
    
    # DQN 설명
    print("\n[2] DQN (Deep Q-Network)란?")
    print("-" * 60)
    print("""
DQN은 신경망을 사용하여 Q-value를 근사하는 강화학습 알고리즘입니다.

주요 특징:
1. 신경망 기반: Q-table 대신 신경망으로 Q-value를 근사
   - 상태 공간이 크거나 연속적인 경우에도 적용 가능
   - 일반화 능력: 비슷한 상태에 대해 유사한 Q-value 예측

2. 경험 리플레이 (Experience Replay)
   - 과거 경험을 버퍼에 저장하고 랜덤 샘플링하여 학습
   - 시간적 상관관계를 깨뜨려 학습 안정성 향상
   - 데이터 효율성: 한 경험을 여러 번 사용 가능

3. 타겟 네트워크 (Target Network)
   - 학습 중인 네트워크와 별도의 타겟 네트워크 사용
   - 타겟 네트워크는 주기적으로 업데이트하여 학습 안정성 향상
   - 이동하는 타겟 문제 해결

4. ε-greedy 탐험
   - 초기에는 높은 탐험률로 다양한 경험 수집
   - 학습이 진행되면서 탐험률 감소하여 최적 정책 활용

DQN의 장점:
- 큰 상태 공간 처리 가능
- 일반화 능력: 비슷한 상태에 대해 유사한 행동 선택
- 연속적인 상태 공간에도 적용 가능

DQN의 한계:
- 블랙잭처럼 작은 상태 공간에서는 Q-table이 더 효율적일 수 있음
- 학습 시간이 오래 걸림
- 하이퍼파라미터 튜닝이 중요함
    """)
    
    # DQN 에이전트 학습
    print("\n[3] DQN 에이전트 학습")
    print("-" * 60)
    print("하이퍼파라미터:")
    print("  - 학습률 (learning_rate): 0.001")
    print("  - 할인율 (gamma): 0.99")
    print("  - 초기 탐험률 (epsilon): 1.0")
    print("  - 탐험률 감소율 (epsilon_decay): 0.995")
    print("  - 최소 탐험률 (epsilon_min): 0.01")
    print("  - 경험 리플레이 버퍼 크기: 10000")
    print("  - 배치 크기: 32")
    print("  - 타겟 네트워크 업데이트 주기: 100")
    print("  - 은닉층 크기: 128")
    print()
    
    agent, training_history = train_dqn_agent(
        num_episodes=10000,
        learning_rate=0.001,
        gamma=0.99,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01,
        memory_size=10000,
        batch_size=32,
        target_update_freq=100,
        hidden_dim=128,
        eval_interval=1000,
        num_eval_episodes=100,
        seed=42
    )
    
    # 최종 평가
    print("\n[4] 최종 평가 (학습된 정책으로 1000판 플레이)")
    print("-" * 60)
    final_stats = evaluate_dqn_agent(agent, num_episodes=1000, seed=42)
    
    print("\n" + "=" * 60)
    print("최종 통계 결과")
    print("=" * 60)
    print(f"총 게임 수: {final_stats['total_episodes']}")
    print(f"승리: {final_stats['wins']}판 ({final_stats['win_rate']:.1f}%)")
    print(f"패배: {final_stats['losses']}판 ({final_stats['loss_rate']:.1f}%)")
    print(f"무승부: {final_stats['draws']}판 ({final_stats['draw_rate']:.1f}%)")
    print(f"총 보상: {final_stats['total_reward']:.2f}")
    print(f"평균 보상: {final_stats['average_reward']:.3f}")
    
    # 학습 통계
    train_stats = agent.get_stats()
    print(f"\n학습 통계:")
    print(f"  총 학습 에피소드: {train_stats['episodes']}")
    print(f"  학습 중 평균 보상: {train_stats['average_reward']:.3f}")
    print(f"  학습 중 승률: {train_stats['win_rate']:.1f}%")
    print(f"  최종 탐험률 (epsilon): {train_stats['epsilon']:.4f}")
    print(f"  경험 리플레이 버퍼 크기: {train_stats['memory_size']}")
    print(f"  네트워크 업데이트 수: {train_stats['updates']}")
    print("=" * 60)
    
    # 학습된 정책으로 1판 플레이 (상세 출력)
    print("\n[5] 학습된 정책으로 1판 플레이 (상세 출력)")
    print("-" * 60)
    env = gym.make("Blackjack-v1")
    agent.play_episode(env, render=True, training=False)
    env.close()
    
    print("\n[6] DQN vs Q-Learning 비교")
    print("-" * 60)
    print("""
블랙잭 같은 작은 상태 공간에서는:
- Q-Learning: Q-table 사용, 빠르고 효율적, 정확한 Q-value 저장
- DQN: 신경망 사용, 일반화 가능하지만 학습 시간이 오래 걸림

큰 상태 공간이나 연속적인 상태에서는:
- Q-Learning: Q-table이 너무 커져서 메모리 문제
- DQN: 신경망으로 일반화하여 효율적으로 처리 가능

실제로 블랙잭에서는 Q-Learning이 더 적합할 수 있지만,
DQN은 더 복잡한 환경에 적용할 수 있는 기초를 제공합니다.
    """)
    
    print("\n✅ DQN 학습 완료!")
    print("다음 단계: 다양한 강화학습 알고리즘 비교 분석")


if __name__ == "__main__":
    main()
