"""
블랙잭 강화학습 프로젝트 - 메인 실행 파일
단계 1: 랜덤 에이전트로 환경 테스트
"""

from agents.random_agent import RandomAgent, test_random_agent
import gymnasium as gym


def main():
    """메인 실행 함수"""
    print("=" * 60)
    print("블랙잭 강화학습 프로젝트 - 단계 1: 환경 테스트")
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
    
    # 초기 상태 확인
    observation, _ = env.reset()
    print(f"\n초기 상태 예시: {observation}")
    print(f"  - observation[0]: 플레이어 카드 합")
    print(f"  - observation[1]: 딜러 오픈 카드")
    print(f"  - observation[2]: 유저블 에이스 여부 (0 또는 1)")
    env.close()
    
    # 랜덤 에이전트로 1판 플레이 (상세 출력)
    print("\n[2] 랜덤 에이전트로 1판 플레이 (상세 출력)")
    print("-" * 60)
    env = gym.make("Blackjack-v1")
    agent = RandomAgent(seed=42)
    agent.play_episode(env, render=True)
    env.close()
    
    # 랜덤 에이전트로 여러 판 플레이 (통계)
    print("\n[3] 랜덤 에이전트로 100판 플레이 (통계)")
    print("-" * 60)
    stats = test_random_agent(num_episodes=100, seed=42)
    
    print("\n" + "=" * 60)
    print("최종 통계 결과")
    print("=" * 60)
    print(f"총 게임 수: {stats['total_episodes']}")
    print(f"승리: {stats['wins']}판 ({stats['win_rate']:.1f}%)")
    print(f"패배: {stats['losses']}판 ({stats['loss_rate']:.1f}%)")
    print(f"무승부: {stats['draws']}판 ({stats['draw_rate']:.1f}%)")
    print(f"총 보상: {stats['total_reward']:.2f}")
    print(f"평균 보상: {stats['average_reward']:.2f}")
    print("=" * 60)
    
    print("\n✅ 환경 테스트 완료!")
    print("다음 단계: Q-Learning 또는 Monte Carlo 방법으로 학습 시작")


if __name__ == "__main__":
    main()

