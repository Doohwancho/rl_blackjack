"""
Markov Decision Process (MDP) 구현
블랙잭 환경을 MDP로 모델링하고, 정책 평가 및 최적 정책 찾기

MDP는 강화학습의 수학적 기초로, 환경을 다음과 같이 모델링합니다:
- S: 상태 공간 (State Space)
- A: 행동 공간 (Action Space)  
- P: 전이 확률 (Transition Probabilities) - P(s'|s,a)
- R: 보상 함수 (Reward Function) - R(s,a,s')
- γ: 할인율 (Discount Factor)
"""

import numpy as np
from collections import defaultdict
from typing import Dict, Tuple, List, Optional
import gymnasium as gym


class BlackjackMDP:
    """
    블랙잭을 MDP로 모델링한 클래스
    
    실제 환경을 시뮬레이션하여 전이 확률과 보상을 추정합니다.
    """
    
    def __init__(self, gamma=0.99, num_samples=10000):
        """
        Args:
            gamma: 할인율 (discount factor)
            num_samples: 전이 확률 추정을 위한 샘플 수
        """
        self.gamma = gamma
        self.num_samples = num_samples
        
        # 상태 공간 정의
        # 상태: (player_sum, dealer_card, usable_ace)
        self.states = []
        for player_sum in range(4, 22):  # 4부터 21까지
            for dealer_card in range(1, 11):  # 1부터 10까지
                for usable_ace in [0, 1]:
                    self.states.append((player_sum, dealer_card, usable_ace))
        
        # 행동 공간: 0 (Stick), 1 (Hit)
        self.actions = [0, 1]
        
        # 전이 확률과 보상을 저장할 딕셔너리
        # P[s][a][s'] = 확률
        # R[s][a][s'] = 보상
        self.transition_probs = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        self.rewards = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        
        # 실제 환경을 사용하여 전이 확률과 보상 추정
        print("MDP 모델 구축 중... (환경 시뮬레이션)")
        self._build_mdp_from_env()
        print(f"MDP 모델 구축 완료: {len(self.states)}개 상태")
    
    def _build_mdp_from_env(self):
        """
        실제 블랙잭 환경을 사용하여 전이 확률과 보상을 추정
        (몬테카를로 샘플링 방식)
        
        각 상태-행동 쌍에 대해 여러 번 샘플링하여 통계를 수집합니다.
        """
        env = gym.make("Blackjack-v1")
        rng = np.random.default_rng(42)
        
        # 각 상태-행동 쌍에 대해 샘플링
        transition_counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        reward_sums = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        
        print(f"  샘플링 중... ({self.num_samples}개 에피소드)")
        
        for sample_idx in range(self.num_samples):
            if (sample_idx + 1) % 1000 == 0:
                print(f"    진행: {sample_idx + 1}/{self.num_samples}")
            
            obs, _ = env.reset()
            state = tuple(obs)
            terminated = False
            truncated = False
            
            # 게임 진행 중 각 상태에서 행동 샘플링
            while not terminated and not truncated:
                # 랜덤 행동 선택하여 게임 진행
                action = rng.choice(self.actions)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                next_state = tuple(next_obs)
                
                # 전이 기록
                transition_counts[state][action][next_state] += 1
                reward_sums[state][action][next_state] += reward
                
                state = next_state
        
        # 확률 정규화
        print("  전이 확률 계산 중...")
        for state in self.states:
            for action in self.actions:
                total_count = sum(transition_counts[state][action].values())
                if total_count > 0:
                    for next_state, count in transition_counts[state][action].items():
                        prob = count / total_count
                        avg_reward = reward_sums[state][action][next_state] / count if count > 0 else 0.0
                        
                        self.transition_probs[state][action][next_state] = prob
                        self.rewards[state][action][next_state] = avg_reward
        
        env.close()
    
    def get_transition_prob(self, state: Tuple, action: int, next_state: Tuple) -> float:
        """전이 확률 P(s'|s,a) 반환"""
        return self.transition_probs[state][action][next_state]
    
    def get_reward(self, state: Tuple, action: int, next_state: Tuple) -> float:
        """보상 R(s,a,s') 반환"""
        return self.rewards[state][action][next_state]
    
    def get_expected_reward(self, state: Tuple, action: int) -> float:
        """
        상태 s에서 행동 a를 취했을 때의 기대 보상
        E[R|s,a] = Σ_{s'} P(s'|s,a) * R(s,a,s')
        """
        expected_reward = 0.0
        for next_state, prob in self.transition_probs[state][action].items():
            reward = self.rewards[state][action][next_state]
            expected_reward += prob * reward
        return expected_reward


class PolicyEvaluator:
    """
    정책 평가 (Policy Evaluation)
    
    주어진 정책 π에 대해 상태 가치 함수 V^π(s)를 계산합니다.
    
    벨만 방정식:
    V^π(s) = Σ_a π(a|s) * Σ_{s'} P(s'|s,a) * [R(s,a,s') + γ * V^π(s')]
    """
    
    def __init__(self, mdp: BlackjackMDP, theta=1e-6):
        self.mdp = mdp
        self.theta = theta
    
    def evaluate(self, policy: Dict[Tuple, Dict[int, float]]) -> Dict[Tuple, float]:
        """
        정책 평가 수행 (반복적 정책 평가)
        
        Args:
            policy: 정책 π(a|s) - 각 상태에서 각 행동을 선택할 확률
            
        Returns:
            V: 상태 가치 함수 V^π(s)
        """
        # 상태 가치 함수 초기화
        V = defaultdict(float)
        
        iteration = 0
        # 반복적 정책 평가
        while True:
            V_new = defaultdict(float)
            delta = 0.0
            
            for state in self.mdp.states:
                # 벨만 방정식으로 V(s) 업데이트
                v = 0.0
                
                for action in self.mdp.actions:
                    action_prob = policy[state].get(action, 0.0)
                    
                    # 다음 상태에 대한 기대값 계산
                    for next_state, trans_prob in self.mdp.transition_probs[state][action].items():
                        reward = self.mdp.rewards[state][action][next_state]
                        # 종료 상태나 정의되지 않은 상태는 가치를 0으로 처리
                        next_value = V.get(next_state, 0.0)
                        v += action_prob * trans_prob * (reward + self.mdp.gamma * next_value)
                
                V_new[state] = v
                delta = max(delta, abs(V_new[state] - V[state]))
            
            V = V_new
            iteration += 1
            
            # 수렴 확인
            if delta < self.theta:
                print(f"  정책 평가 수렴: {iteration}회 반복, delta={delta:.6f}")
                break
            if iteration >= 1000:  # 최대 반복 제한
                print(f"  정책 평가 중단: {iteration}회 반복 후 중단, delta={delta:.6f}")
                break
        
        return dict(V)


class ValueIteration:
    """
    가치 반복 (Value Iteration)
    
    최적 가치 함수 V*(s)를 찾고, 이를 통해 최적 정책 π*를 도출합니다.
    
    벨만 최적 방정식:
    V*(s) = max_a Σ_{s'} P(s'|s,a) * [R(s,a,s') + γ * V*(s')]
    """
    
    def __init__(self, mdp: BlackjackMDP, theta=1e-6):
        self.mdp = mdp
        self.theta = theta
    
    def iterate(self) -> Tuple[Dict[Tuple, float], Dict[Tuple, int]]:
        """
        가치 반복 수행
        
        Returns:
            V: 최적 가치 함수 V*(s)
            policy: 최적 정책 π*(s) (각 상태에서 최적 행동)
        """
        # 가치 함수 초기화
        V = defaultdict(float)
        
        iteration = 0
        # 반복
        while True:
            V_new = defaultdict(float)
            delta = 0.0
            
            for state in self.mdp.states:
                # 각 행동에 대한 Q-value 계산
                q_values = []
                for action in self.mdp.actions:
                    q = 0.0
                    for next_state, trans_prob in self.mdp.transition_probs[state][action].items():
                        reward = self.mdp.rewards[state][action][next_state]
                        # 종료 상태나 정의되지 않은 상태는 가치를 0으로 처리
                        next_value = V.get(next_state, 0.0)
                        q += trans_prob * (reward + self.mdp.gamma * next_value)
                    q_values.append(q)
                
                # 최대값 선택 (벨만 최적 방정식)
                V_new[state] = max(q_values)
                delta = max(delta, abs(V_new[state] - V[state]))
            
            V = V_new
            iteration += 1
            
            # 수렴 확인
            if delta < self.theta:
                print(f"  가치 반복 수렴: {iteration}회 반복, delta={delta:.6f}")
                break
            if iteration >= 1000:  # 최대 반복 제한
                print(f"  가치 반복 중단: {iteration}회 반복 후 중단, delta={delta:.6f}")
                break
        
        # 최적 정책 도출
        print("  최적 정책 도출 중...")
        policy = {}
        for state in self.mdp.states:
            q_values = []
            for action in self.mdp.actions:
                q = 0.0
                for next_state, trans_prob in self.mdp.transition_probs[state][action].items():
                    reward = self.mdp.rewards[state][action][next_state]
                    # 종료 상태나 정의되지 않은 상태는 가치를 0으로 처리
                    next_value = V.get(next_state, 0.0)
                    q += trans_prob * (reward + self.mdp.gamma * next_value)
                q_values.append(q)
            
            # 최고 Q-value를 가진 행동 선택
            policy[state] = np.argmax(q_values)
        
        return dict(V), policy


class PolicyIteration:
    """
    정책 반복 (Policy Iteration)
    
    정책 평가와 정책 개선을 반복하여 최적 정책을 찾습니다.
    """
    
    def __init__(self, mdp: BlackjackMDP, theta=1e-6):
        self.mdp = mdp
        self.theta = theta
        self.evaluator = PolicyEvaluator(mdp, theta)
    
    def iterate(self) -> Tuple[Dict[Tuple, float], Dict[Tuple, int]]:
        """
        정책 반복 수행
        
        Returns:
            V: 최적 가치 함수 V*(s)
            policy: 최적 정책 π*(s)
        """
        # 정책 초기화 (랜덤 정책)
        policy = {}
        for state in self.mdp.states:
            policy[state] = {0: 0.5, 1: 0.5}  # 각 행동을 50% 확률로 선택
        
        iteration = 0
        while True:
            iteration += 1
            print(f"  정책 반복 {iteration}회차...")
            
            # 1. 정책 평가
            V = self.evaluator.evaluate(policy)
            
            # 2. 정책 개선
            policy_stable = True
            policy_new = {}
            
            for state in self.mdp.states:
                # 현재 정책에서 선택하는 행동
                old_action = max(policy[state].items(), key=lambda x: x[1])[0]
                
                # 각 행동에 대한 Q-value 계산
                q_values = []
                for action in self.mdp.actions:
                    q = 0.0
                    for next_state, trans_prob in self.mdp.transition_probs[state][action].items():
                        reward = self.mdp.rewards[state][action][next_state]
                        # 종료 상태나 정의되지 않은 상태는 가치를 0으로 처리
                        next_value = V.get(next_state, 0.0)
                        q += trans_prob * (reward + self.mdp.gamma * next_value)
                    q_values.append(q)
                
                # 최고 Q-value를 가진 행동 선택
                best_action = np.argmax(q_values)
                policy_new[state] = {best_action: 1.0}
                
                # 다른 행동의 확률은 0
                for action in self.mdp.actions:
                    if action != best_action:
                        policy_new[state][action] = 0.0
                
                # 정책이 변경되었는지 확인
                if best_action != old_action:
                    policy_stable = False
            
            policy = policy_new
            
            # 정책이 안정적이면 종료
            if policy_stable:
                print(f"  정책 반복 완료: {iteration}회 반복")
                break
        
        # 정책을 결정론적 정책으로 변환
        deterministic_policy = {}
        for state in self.mdp.states:
            deterministic_policy[state] = max(policy[state].items(), key=lambda x: x[1])[0]
        
        return V, deterministic_policy


def create_random_policy(mdp: BlackjackMDP) -> Dict[Tuple, Dict[int, float]]:
    """랜덤 정책 생성 (각 행동을 동일한 확률로 선택)"""
    policy = {}
    for state in mdp.states:
        policy[state] = {0: 0.5, 1: 0.5}
    return policy


def evaluate_policy_on_env(policy: Dict[Tuple, int], num_episodes=1000, seed=42):
    """
    실제 환경에서 정책 평가
    
    Args:
        policy: 정책 (state -> action)
        num_episodes: 평가할 에피소드 수
        seed: 랜덤 시드
        
    Returns:
        stats: 통계 정보
    """
    env = gym.make("Blackjack-v1")
    
    wins = 0
    losses = 0
    draws = 0
    total_reward = 0
    
    for _ in range(num_episodes):
        obs, _ = env.reset()
        state = tuple(obs)
        terminated = False
        truncated = False
        
        while not terminated and not truncated:
            # 정책에 따라 행동 선택
            action = policy.get(state, 0)  # 기본값: Stick
            obs, reward, terminated, truncated, _ = env.step(action)
            state = tuple(obs)
        
        total_reward += reward
        if reward > 0:
            wins += 1
        elif reward < 0:
            losses += 1
        else:
            draws += 1
    
    env.close()
    
    return {
        'total_episodes': num_episodes,
        'wins': wins,
        'losses': losses,
        'draws': draws,
        'win_rate': wins / num_episodes * 100,
        'loss_rate': losses / num_episodes * 100,
        'draw_rate': draws / num_episodes * 100,
        'total_reward': total_reward,
        'average_reward': total_reward / num_episodes
    }
