"""
블랙잭 강화학습 프로젝트 - 메인 실행 파일
단계 3: SARSA 에이전트 학습 및 평가
"""

from agents.sarsa_agent import SARSAAgent, train_sarsa_agent, evaluate_sarsa_agent
import gymnasium as gym


def main():
    """메인 실행 함수"""
    print("=" * 60)
    print("블랙잭 강화학습 프로젝트 - 단계 3: SARSA")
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
    
    # SARSA 에이전트 학습
    print("\n[2] SARSA 에이전트 학습")
    print("-" * 60)
    print("하이퍼파라미터:")
    print("  - 학습률 (alpha): 0.1")
    print("  - 할인율 (gamma): 0.99")
    print("  - 초기 탐험률 (epsilon): 0.1")
    print("  - 탐험률 감소율 (epsilon_decay): 0.9995")
    print("  - 최소 탐험률 (epsilon_min): 0.01")
    print()
    print("SARSA는 on-policy 알고리즘입니다:")
    print("  - 실제로 선택한 행동의 Q-value를 사용하여 업데이트")
    print("  - Q-Learning과 달리 max Q가 아닌 실제 행동의 Q-value 사용")
    print()
    
    agent, training_history = train_sarsa_agent(
        num_episodes=10000,
        alpha=0.1,
        gamma=0.99,
        epsilon=0.1,
        epsilon_decay=0.9995,
        epsilon_min=0.01,
        seed=42,
        eval_interval=1000,
        num_eval_episodes=100
    )
    
    # 최종 평가
    print("\n[3] 최종 평가 (학습된 정책으로 1000판 플레이)")
    print("-" * 60)
    final_stats = evaluate_sarsa_agent(agent, num_episodes=1000, seed=42)
    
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
    print(f"  Q-table 크기: {train_stats['q_table_size']} 상태")
    print("=" * 60)
    
    # 학습된 정책으로 1판 플레이 (상세 출력)
    print("\n[4] 학습된 정책으로 1판 플레이 (상세 출력)")
    print("-" * 60)
    env = gym.make("Blackjack-v1")
    agent.play_episode(env, render=True)
    env.close()
    
    print("\n✅ SARSA 학습 완료!")
    print("다음 단계: Q-Learning과 SARSA 비교 분석")


if __name__ == "__main__":
    main()
