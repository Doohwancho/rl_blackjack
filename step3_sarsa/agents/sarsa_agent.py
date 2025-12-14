"""
SARSA 에이전트: SARSA 알고리즘을 사용하여 블랙잭을 학습하는 에이전트
"""

import gymnasium as gym
import numpy as np
from collections import defaultdict


class SARSAAgent:
    """SARSA 알고리즘을 사용하는 에이전트 (on-policy)"""
    
    def __init__(self, alpha=0.1, gamma=0.99, epsilon=0.1, epsilon_decay=0.9995, epsilon_min=0.01, seed=None):
        """
        Args:
            alpha: 학습률 (learning rate)
            gamma: 할인율 (discount factor)
            epsilon: 탐험률 (exploration rate) - ε-greedy 정책
            epsilon_decay: epsilon 감소율 (매 에피소드마다 epsilon *= epsilon_decay)
            epsilon_min: epsilon 최소값
            seed: 랜덤 시드
        """
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Q-table: state -> action -> Q-value
        # state는 (player_sum, dealer_card, usable_ace) 튜플
        self.q_table = defaultdict(lambda: defaultdict(float))
        
        # 통계 추적
        self.training_stats = {
            'episodes': 0,
            'total_reward': 0,
            'wins': 0,
            'losses': 0,
            'draws': 0
        }
        
        self.rng = np.random.default_rng(seed)
    
    def _state_to_key(self, observation):
        """
        observation을 Q-table의 키로 변환
        
        Args:
            observation: (player_sum, dealer_card, usable_ace) 튜플
            
        Returns:
            state_key: Q-table에서 사용할 키
        """
        return tuple(observation)
    
    def select_action(self, observation, training=True):
        """
        ε-greedy 정책으로 행동 선택
        
        Args:
            observation: 현재 상태 (player_sum, dealer_card, usable_ace)
            training: 학습 모드인지 여부 (False면 epsilon 무시하고 greedy)
            
        Returns:
            action: 0 (Stick) 또는 1 (Hit)
        """
        state_key = self._state_to_key(observation)
        
        # 탐험: 랜덤 행동 선택
        if training and self.rng.random() < self.epsilon:
            return self.rng.integers(0, 2)
        
        # 활용: Q-table에서 최고 Q-value를 가진 행동 선택
        q_values = [
            self.q_table[state_key][0],  # Stick
            self.q_table[state_key][1]   # Hit
        ]
        
        # 최대값을 가진 행동 선택 (동점이면 랜덤)
        max_q = max(q_values)
        best_actions = [a for a in [0, 1] if q_values[a] == max_q]
        return self.rng.choice(best_actions)
    
    def update_q_value(self, state, action, reward, next_state, next_action, done):
        """
        Q-value 업데이트 (SARSA 업데이트 규칙)
        
        Q(S_t, A_t) <- Q(S_t, A_t) + α[R_{t+1} + γ * Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)]
        
        SARSA는 on-policy 알고리즘으로, 실제로 선택한 다음 행동의 Q-value를 사용합니다.
        Q-Learning과 달리 max Q가 아닌 실제 선택한 행동의 Q-value를 사용합니다.
        
        Args:
            state: 현재 상태
            action: 선택한 행동
            reward: 받은 보상
            next_state: 다음 상태
            next_action: 다음 상태에서 실제로 선택한 행동 (SARSA의 핵심!)
            done: 에피소드 종료 여부
        """
        state_key = self._state_to_key(state)
        
        # 현재 Q-value
        current_q = self.q_table[state_key][action]
        
        # 목표 Q-value 계산
        if done:
            # 종료 상태: 즉시 보상만
            target_q = reward
        else:
            # 다음 상태에서 실제로 선택한 행동의 Q-value (SARSA의 핵심!)
            next_state_key = self._state_to_key(next_state)
            next_q = self.q_table[next_state_key][next_action]
            target_q = reward + self.gamma * next_q
        
        # Q-value 업데이트
        self.q_table[state_key][action] = current_q + self.alpha * (target_q - current_q)
    
    def train_episode(self, env):
        """
        한 에피소드를 학습 (SARSA)
        
        SARSA는 on-policy 알고리즘이므로:
        1. 현재 상태에서 행동 선택
        2. 환경에 행동 전달하여 다음 상태와 보상 받음
        3. 다음 상태에서 행동 선택 (실제로 선택할 행동)
        4. Q-value 업데이트 (다음 행동의 Q-value 사용)
        
        Args:
            env: gymnasium 환경
            
        Returns:
            episode_info: 에피소드 정보 (reward, steps, final_state)
        """
        observation, _ = env.reset()
        terminated = False
        truncated = False
        total_reward = 0
        steps = 0
        
        # 초기 행동 선택
        action = self.select_action(observation, training=True)
        
        while not terminated and not truncated:
            # 환경에 행동 전달
            next_observation, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            steps += 1
            
            # 다음 상태에서 행동 선택 (SARSA: 실제로 선택할 행동)
            if not (terminated or truncated):
                next_action = self.select_action(next_observation, training=True)
            else:
                next_action = None  # 종료 상태에서는 다음 행동 없음
            
            # Q-value 업데이트 (SARSA 업데이트 규칙)
            self.update_q_value(
                observation, action, reward, next_observation, next_action, terminated or truncated
            )
            
            # 다음 스텝을 위해 상태와 행동 업데이트
            observation = next_observation
            action = next_action
        
        # 통계 업데이트
        self.training_stats['episodes'] += 1
        self.training_stats['total_reward'] += total_reward
        if total_reward > 0:
            self.training_stats['wins'] += 1
        elif total_reward < 0:
            self.training_stats['losses'] += 1
        else:
            self.training_stats['draws'] += 1
        
        # Epsilon 감소 (최소값 유지)
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        return {
            'reward': total_reward,
            'steps': steps,
            'final_state': observation
        }
    
    def play_episode(self, env, render=False):
        """
        한 에피소드를 플레이 (학습 없이, greedy 정책 사용)
        
        Args:
            env: gymnasium 환경
            render: 게임 과정을 출력할지 여부
            
        Returns:
            episode_info: 에피소드 정보
        """
        observation, _ = env.reset()
        terminated = False
        truncated = False
        total_reward = 0
        steps = 0
        
        if render:
            print(f"\n=== 게임 시작 ===")
            print(f"초기 상태: {observation}")
        
        while not terminated and not truncated:
            # Greedy 정책으로 행동 선택 (학습 모드 아님)
            action = self.select_action(observation, training=False)
            
            if render:
                action_name = "Hit" if action == 1 else "Stick"
                print(f"턴 {steps + 1}: {action_name} 선택", end="")
                
                # Q-value 출력
                state_key = self._state_to_key(observation)
                q_stick = self.q_table[state_key][0]
                q_hit = self.q_table[state_key][1]
                print(f" (Q(Stick)={q_stick:.3f}, Q(Hit)={q_hit:.3f})")
            
            # 환경에 행동 전달
            observation, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            steps += 1
            
            if render:
                print(f"  상태: {observation}, 보상: {reward}")
        
        if render:
            result = "승리" if total_reward > 0 else ("패배" if total_reward < 0 else "무승부")
            print(f"게임 종료: {result} (보상: {total_reward}, 턴 수: {steps})")
        
        return {
            'reward': total_reward,
            'steps': steps,
            'final_state': observation
        }
    
    def get_stats(self):
        """학습 통계 반환"""
        episodes = self.training_stats['episodes']
        if episodes == 0:
            return None
        
        return {
            'episodes': episodes,
            'total_reward': self.training_stats['total_reward'],
            'average_reward': self.training_stats['total_reward'] / episodes,
            'wins': self.training_stats['wins'],
            'losses': self.training_stats['losses'],
            'draws': self.training_stats['draws'],
            'win_rate': self.training_stats['wins'] / episodes * 100,
            'loss_rate': self.training_stats['losses'] / episodes * 100,
            'draw_rate': self.training_stats['draws'] / episodes * 100,
            'epsilon': self.epsilon,
            'q_table_size': len(self.q_table)
        }


def train_sarsa_agent(num_episodes=10000, alpha=0.1, gamma=0.99, epsilon=0.1, 
                      epsilon_decay=0.9995, epsilon_min=0.01, seed=42, 
                      eval_interval=1000, num_eval_episodes=100):
    """
    SARSA 에이전트 학습 및 평가
    
    Args:
        num_episodes: 학습할 에피소드 수
        alpha: 학습률
        gamma: 할인율
        epsilon: 초기 탐험률
        epsilon_decay: epsilon 감소율
        epsilon_min: epsilon 최소값
        seed: 랜덤 시드
        eval_interval: 평가 간격 (에피소드 수)
        num_eval_episodes: 평가 시 플레이할 에피소드 수
        
    Returns:
        agent: 학습된 에이전트
        training_history: 학습 히스토리
    """
    env = gym.make("Blackjack-v1")
    agent = SARSAAgent(
        alpha=alpha, gamma=gamma, epsilon=epsilon,
        epsilon_decay=epsilon_decay, epsilon_min=epsilon_min, seed=seed
    )
    
    training_history = []
    
    print(f"SARSA 에이전트 학습 시작 ({num_episodes} 에피소드)")
    print("=" * 60)
    
    for episode in range(num_episodes):
        # 학습
        agent.train_episode(env)
        
        # 주기적 평가
        if (episode + 1) % eval_interval == 0:
            eval_stats = evaluate_sarsa_agent(agent, num_eval_episodes, seed=seed)
            training_history.append({
                'episode': episode + 1,
                'eval_stats': eval_stats,
                'epsilon': agent.epsilon
            })
            
            print(f"\n에피소드 {episode + 1}/{num_episodes}")
            print(f"  Epsilon: {agent.epsilon:.4f}")
            print(f"  평가 결과 ({num_eval_episodes}판):")
            print(f"    승률: {eval_stats['win_rate']:.1f}%")
            print(f"    평균 보상: {eval_stats['average_reward']:.3f}")
            print(f"    Q-table 크기: {agent.get_stats()['q_table_size']}")
    
    env.close()
    
    return agent, training_history


def evaluate_sarsa_agent(agent, num_episodes=100, seed=None):
    """
    SARSA 에이전트 평가 (학습 없이 greedy 정책으로 플레이)
    
    Args:
        agent: 평가할 에이전트
        num_episodes: 평가할 에피소드 수
        seed: 랜덤 시드
        
    Returns:
        stats: 평가 통계
    """
    env = gym.make("Blackjack-v1")
    
    wins = 0
    losses = 0
    draws = 0
    total_reward = 0
    
    for _ in range(num_episodes):
        result = agent.play_episode(env, render=False)
        total_reward += result['reward']
        
        if result['reward'] > 0:
            wins += 1
        elif result['reward'] < 0:
            losses += 1
        else:
            draws += 1
    
    env.close()
    
    stats = {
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
    
    return stats


if __name__ == "__main__":
    # 간단한 테스트
    print("=" * 60)
    print("SARSA 에이전트 테스트")
    print("=" * 60)
    
    # 학습
    agent, history = train_sarsa_agent(
        num_episodes=5000,
        eval_interval=1000,
        num_eval_episodes=100
    )
    
    # 최종 평가
    print("\n" + "=" * 60)
    print("최종 평가")
    print("=" * 60)
    final_stats = evaluate_sarsa_agent(agent, num_episodes=1000)
    
    print(f"총 게임 수: {final_stats['total_episodes']}")
    print(f"승리: {final_stats['wins']}판 ({final_stats['win_rate']:.1f}%)")
    print(f"패배: {final_stats['losses']}판 ({final_stats['loss_rate']:.1f}%)")
    print(f"무승부: {final_stats['draws']}판 ({final_stats['draw_rate']:.1f}%)")
    print(f"평균 보상: {final_stats['average_reward']:.3f}")
    print("=" * 60)
    
    # 학습된 정책으로 1판 플레이
    print("\n학습된 정책으로 1판 플레이:")
    env = gym.make("Blackjack-v1")
    agent.play_episode(env, render=True)
    env.close()
