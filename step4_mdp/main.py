"""
블랙잭 강화학습 프로젝트 - 메인 실행 파일
단계 4: Markov Decision Process (MDP) 구현 및 분석
"""

from mdp import (
    BlackjackMDP, 
    PolicyEvaluator, 
    ValueIteration, 
    PolicyIteration,
    create_random_policy,
    evaluate_policy_on_env
)
import numpy as np


def main():
    """메인 실행 함수"""
    print("=" * 60)
    print("블랙잭 강화학습 프로젝트 - 단계 4: MDP (Markov Decision Process)")
    print("=" * 60)
    
    print("\n[1] MDP란 무엇인가?")
    print("-" * 60)
    print("""
MDP (Markov Decision Process)는 강화학습의 수학적 기초입니다.

MDP 구성 요소:
1. S (State Space): 상태 공간 - 에이전트가 관찰할 수 있는 모든 상태
2. A (Action Space): 행동 공간 - 에이전트가 취할 수 있는 모든 행동
3. P (Transition Probabilities): 전이 확률 - P(s'|s,a)
   → 상태 s에서 행동 a를 취했을 때 다음 상태 s'로 전이할 확률
4. R (Reward Function): 보상 함수 - R(s,a,s')
   → 상태 s에서 행동 a를 취해 상태 s'로 전이했을 때 받는 보상
5. γ (Discount Factor): 할인율 - 미래 보상에 대한 가중치

왜 중요한가?
- 강화학습의 수학적 기초: 모든 강화학습 알고리즘은 MDP를 기반으로 함
- 최적 정책 찾기: MDP를 통해 이론적으로 최적 정책을 찾을 수 있음
- 환경 이해: 환경의 구조를 명확히 이해할 수 있음
- 알고리즘 이해: Q-Learning, SARSA 등이 왜 작동하는지 이해 가능
    """)
    
    # MDP 생성
    print("\n[2] 블랙잭 MDP 모델 구축")
    print("-" * 60)
    mdp = BlackjackMDP(gamma=0.99, num_samples=5000)
    
    print(f"\nMDP 정보:")
    print(f"  상태 수: {len(mdp.states)}")
    print(f"  행동 수: {len(mdp.actions)}")
    print(f"  할인율 (γ): {mdp.gamma}")
    
    # 정책 평가 예제
    print("\n[3] 정책 평가 (Policy Evaluation)")
    print("-" * 60)
    print("""
정책 평가는 주어진 정책의 가치를 계산합니다.
벨만 방정식: V^π(s) = Σ_a π(a|s) * Σ_{s'} P(s'|s,a) * [R(s,a,s') + γ * V^π(s')]
    """)
    
    # 랜덤 정책 평가
    random_policy = create_random_policy(mdp)
    evaluator = PolicyEvaluator(mdp, theta=1e-6)
    print("랜덤 정책 평가 중...")
    V_random = evaluator.evaluate(random_policy)
    
    # 몇 가지 상태의 가치 출력
    print("\n랜덤 정책의 상태 가치 (일부):")
    sample_states = [
        (20, 10, 0),  # 플레이어 20, 딜러 10, 에이스 없음
        (15, 7, 0),   # 플레이어 15, 딜러 7, 에이스 없음
        (12, 2, 1),   # 플레이어 12, 딜러 2, 에이스 있음
    ]
    for state in sample_states:
        if state in V_random:
            print(f"  V({state}) = {V_random[state]:.4f}")
    
    # 가치 반복
    print("\n[4] 가치 반복 (Value Iteration)")
    print("-" * 60)
    print("""
가치 반복은 최적 가치 함수 V*(s)를 찾습니다.
벨만 최적 방정식: V*(s) = max_a Σ_{s'} P(s'|s,a) * [R(s,a,s') + γ * V*(s')]

가치 반복의 특징:
- 정책 평가와 정책 개선을 동시에 수행
- 최적 가치 함수를 찾은 후 최적 정책 도출
- 수렴이 보장됨
    """)
    
    value_iter = ValueIteration(mdp, theta=1e-6)
    print("가치 반복 수행 중...")
    V_optimal, policy_vi = value_iter.iterate()
    
    print(f"\n최적 가치 함수의 상태 가치 (일부):")
    for state in sample_states:
        if state in V_optimal:
            action = policy_vi.get(state, 0)
            action_name = "Hit" if action == 1 else "Stick"
            print(f"  V*({state}) = {V_optimal[state]:.4f}, 최적 행동: {action_name}")
    
    # 정책 반복
    print("\n[5] 정책 반복 (Policy Iteration)")
    print("-" * 60)
    print("""
정책 반복은 정책 평가와 정책 개선을 반복하여 최적 정책을 찾습니다.

과정:
1. 정책 평가: 현재 정책의 가치 함수 계산
2. 정책 개선: 가치 함수를 기반으로 더 나은 정책 찾기
3. 정책이 안정될 때까지 반복

정책 반복의 특징:
- 가치 반복보다 빠르게 수렴할 수 있음
- 각 단계에서 정책이 개선됨
    """)
    
    policy_iter = PolicyIteration(mdp, theta=1e-6)
    print("정책 반복 수행 중...")
    V_pi, policy_pi = policy_iter.iterate()
    
    # 실제 환경에서 정책 평가
    print("\n[6] 실제 환경에서 정책 평가")
    print("-" * 60)
    print("가치 반복으로 찾은 최적 정책을 실제 환경에서 테스트합니다.")
    
    stats_vi = evaluate_policy_on_env(policy_vi, num_episodes=1000, seed=42)
    
    print("\n" + "=" * 60)
    print("가치 반복 정책의 성능")
    print("=" * 60)
    print(f"총 게임 수: {stats_vi['total_episodes']}")
    print(f"승리: {stats_vi['wins']}판 ({stats_vi['win_rate']:.1f}%)")
    print(f"패배: {stats_vi['losses']}판 ({stats_vi['loss_rate']:.1f}%)")
    print(f"무승부: {stats_vi['draws']}판 ({stats_vi['draw_rate']:.1f}%)")
    print(f"평균 보상: {stats_vi['average_reward']:.3f}")
    print("=" * 60)
    
    print("\n[7] MDP의 중요성 요약")
    print("-" * 60)
    print("""
1. 수학적 기초
   - 강화학습의 모든 알고리즘은 MDP를 기반으로 함
   - Q-Learning, SARSA, Policy Gradient 등 모두 MDP의 특수한 경우

2. 최적 정책 찾기
   - MDP를 완전히 알고 있다면, 이론적으로 최적 정책을 찾을 수 있음
   - 가치 반복, 정책 반복 등은 최적 정책을 보장함

3. 환경 이해
   - 전이 확률과 보상 함수를 통해 환경의 구조를 명확히 이해
   - 어떤 상태에서 어떤 행동이 좋은지 이론적으로 분석 가능

4. 알고리즘 이해
   - Q-Learning이 왜 작동하는지 이해 (벨만 최적 방정식 기반)
   - 탐험과 활용의 균형이 왜 중요한지 이해

5. 실제 응용
   - 로봇 제어, 게임 AI, 자원 할당 등 다양한 분야에서 사용
   - 환경을 MDP로 모델링하면 강화학습 적용 가능
    """)
    
    print("\n✅ MDP 분석 완료!")
    print("다음 단계: 실제 환경에서 학습한 정책과 MDP로 찾은 정책 비교")


if __name__ == "__main__":
    main()
