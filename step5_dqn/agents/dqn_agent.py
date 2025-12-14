"""
DQN (Deep Q-Network) 에이전트: 신경망을 사용하여 Q-value를 근사하는 에이전트
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque, namedtuple
import random


# 경험을 저장하기 위한 namedtuple
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


class QNetwork(nn.Module):
    """Q-value를 근사하는 신경망"""
    
    def __init__(self, state_dim=3, action_dim=2, hidden_dim=128):
        """
        Args:
            state_dim: 상태 차원 (player_sum, dealer_card, usable_ace) = 3
            action_dim: 행동 차원 (Stick, Hit) = 2
            hidden_dim: 은닉층 크기
        """
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        """순전파"""
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class ReplayBuffer:
    """경험 리플레이 버퍼"""
    
    def __init__(self, capacity=10000):
        """
        Args:
            capacity: 버퍼 최대 크기
        """
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """경험 추가"""
        self.buffer.append(Experience(state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        """배치 샘플링"""
        batch = random.sample(self.buffer, batch_size)
        states = torch.FloatTensor([e.state for e in batch])
        actions = torch.LongTensor([e.action for e in batch])
        rewards = torch.FloatTensor([e.reward for e in batch])
        next_states = torch.FloatTensor([e.next_state for e in batch])
        dones = torch.BoolTensor([e.done for e in batch])
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """DQN (Deep Q-Network) 에이전트"""
    
    def __init__(
        self,
        state_dim=3,
        action_dim=2,
        hidden_dim=128,
        learning_rate=0.001,
        gamma=0.99,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01,
        memory_size=10000,
        batch_size=32,
        target_update_freq=100,
        device=None,
        seed=None
    ):
        """
        Args:
            state_dim: 상태 차원
            action_dim: 행동 차원
            hidden_dim: 은닉층 크기
            learning_rate: 학습률
            gamma: 할인율
            epsilon: 초기 탐험률
            epsilon_decay: epsilon 감소율
            epsilon_min: epsilon 최소값
            memory_size: 경험 리플레이 버퍼 크기
            batch_size: 배치 크기
            target_update_freq: 타겟 네트워크 업데이트 주기
            device: 사용할 디바이스 (None이면 자동 선택)
            seed: 랜덤 시드
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        # 디바이스 설정
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        # 신경망 생성
        self.q_network = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_network = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()  # 타겟 네트워크는 평가 모드로
        
        # 옵티마이저
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # 경험 리플레이 버퍼
        self.memory = ReplayBuffer(memory_size)
        
        # 통계 추적
        self.training_stats = {
            'episodes': 0,
            'total_reward': 0,
            'wins': 0,
            'losses': 0,
            'draws': 0,
            'updates': 0
        }
        
        # 랜덤 시드 설정
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
        
        self.rng = np.random.default_rng(seed)
    
    def _state_to_tensor(self, observation):
        """상태를 텐서로 변환"""
        return torch.FloatTensor(observation).to(self.device)
    
    def select_action(self, observation, training=True):
        """
        ε-greedy 정책으로 행동 선택
        
        Args:
            observation: 현재 상태 (player_sum, dealer_card, usable_ace)
            training: 학습 모드인지 여부
            
        Returns:
            action: 0 (Stick) 또는 1 (Hit)
        """
        # 탐험: 랜덤 행동 선택
        if training and self.rng.random() < self.epsilon:
            return self.rng.integers(0, 2)
        
        # 활용: 신경망으로 Q-value 예측 후 최고 행동 선택
        with torch.no_grad():
            state_tensor = self._state_to_tensor(observation).unsqueeze(0)
            q_values = self.q_network(state_tensor)
            action = q_values.argmax().item()
        
        return action
    
    def store_experience(self, state, action, reward, next_state, done):
        """경험을 리플레이 버퍼에 저장"""
        self.memory.push(state, action, reward, next_state, done)
    
    def train_step(self):
        """한 스텝 학습 (배치 업데이트)"""
        # 충분한 경험이 쌓이지 않았으면 학습하지 않음
        if len(self.memory) < self.batch_size:
            return
        
        # 배치 샘플링
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        # 현재 Q-value 계산
        q_values = self.q_network(states)
        q_value = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # 타겟 Q-value 계산 (Double DQN 스타일)
        with torch.no_grad():
            # 다음 상태에서 최고 행동 선택 (현재 네트워크 사용)
            next_q_values = self.q_network(next_states)
            next_actions = next_q_values.argmax(1)
            # 타겟 네트워크로 Q-value 계산
            next_q_values_target = self.target_network(next_states)
            next_q_value = next_q_values_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)
            # 타겟 계산
            target_q_value = rewards + (self.gamma * next_q_value * ~dones)
        
        # 손실 계산 및 역전파
        loss = nn.MSELoss()(q_value, target_q_value)
        
        self.optimizer.zero_grad()
        loss.backward()
        # 그래디언트 클리핑 (안정성을 위해)
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        self.training_stats['updates'] += 1
        
        # 타겟 네트워크 업데이트
        if self.training_stats['updates'] % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
    
    def update_epsilon(self):
        """epsilon 업데이트"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def play_episode(self, env, render=False, training=False):
        """
        한 에피소드 플레이
        
        Args:
            env: 환경
            render: 상세 출력 여부
            training: 학습 모드 여부
            
        Returns:
            total_reward: 총 보상
            steps: 스텝 수
        """
        observation, info = env.reset()
        total_reward = 0
        steps = 0
        
        if render:
            print(f"\n게임 시작!")
            print(f"초기 상태: 플레이어 합={observation[0]}, 딜러 카드={observation[1]}, 에이스={observation[2]}")
        
        while True:
            # 행동 선택
            action = self.select_action(observation, training=training)
            
            if render:
                action_name = "Hit" if action == 1 else "Stick"
                print(f"스텝 {steps + 1}: {action_name} 선택")
            
            # 행동 실행
            next_observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # 경험 저장 (학습 모드일 때만)
            if training:
                self.store_experience(observation, action, reward, next_observation, done)
                # 학습 (매 스텝마다)
                self.train_step()
            
            total_reward += reward
            steps += 1
            
            if render:
                print(f"  → 다음 상태: 플레이어 합={next_observation[0]}, 딜러 카드={next_observation[1]}, 에이스={next_observation[2]}")
                print(f"  → 보상: {reward}")
            
            if done:
                if render:
                    if reward > 0:
                        print(f"게임 종료: 승리! (보상: {reward})")
                    elif reward < 0:
                        print(f"게임 종료: 패배! (보상: {reward})")
                    else:
                        print(f"게임 종료: 무승부! (보상: {reward})")
                break
            
            observation = next_observation
        
        return total_reward, steps
    
    def get_stats(self):
        """학습 통계 반환"""
        stats = self.training_stats.copy()
        if stats['episodes'] > 0:
            stats['average_reward'] = stats['total_reward'] / stats['episodes']
            total_games = stats['wins'] + stats['losses'] + stats['draws']
            if total_games > 0:
                stats['win_rate'] = (stats['wins'] / total_games) * 100
                stats['loss_rate'] = (stats['losses'] / total_games) * 100
                stats['draw_rate'] = (stats['draws'] / total_games) * 100
            else:
                stats['win_rate'] = 0
                stats['loss_rate'] = 0
                stats['draw_rate'] = 0
        else:
            stats['average_reward'] = 0
            stats['win_rate'] = 0
            stats['loss_rate'] = 0
            stats['draw_rate'] = 0
        stats['epsilon'] = self.epsilon
        stats['memory_size'] = len(self.memory)
        return stats


def train_dqn_agent(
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
):
    """
    DQN 에이전트 학습
    
    Args:
        num_episodes: 학습 에피소드 수
        learning_rate: 학습률
        gamma: 할인율
        epsilon: 초기 탐험률
        epsilon_decay: epsilon 감소율
        epsilon_min: epsilon 최소값
        memory_size: 경험 리플레이 버퍼 크기
        batch_size: 배치 크기
        target_update_freq: 타겟 네트워크 업데이트 주기
        hidden_dim: 은닉층 크기
        eval_interval: 평가 주기
        num_eval_episodes: 평가 에피소드 수
        seed: 랜덤 시드
        
    Returns:
        agent: 학습된 에이전트
        training_history: 학습 히스토리
    """
    env = gym.make("Blackjack-v1")
    agent = DQNAgent(
        learning_rate=learning_rate,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        epsilon_min=epsilon_min,
        memory_size=memory_size,
        batch_size=batch_size,
        target_update_freq=target_update_freq,
        hidden_dim=hidden_dim,
        seed=seed
    )
    
    training_history = {
        'episodes': [],
        'rewards': [],
        'eval_rewards': [],
        'eval_win_rates': []
    }
    
    print(f"학습 시작 (총 {num_episodes} 에피소드)")
    print(f"디바이스: {agent.device}")
    
    for episode in range(num_episodes):
        # 에피소드 플레이
        total_reward, steps = agent.play_episode(env, training=True)
        
        # 통계 업데이트
        agent.training_stats['episodes'] += 1
        agent.training_stats['total_reward'] += total_reward
        
        if total_reward > 0:
            agent.training_stats['wins'] += 1
        elif total_reward < 0:
            agent.training_stats['losses'] += 1
        else:
            agent.training_stats['draws'] += 1
        
        # epsilon 업데이트
        agent.update_epsilon()
        
        # 히스토리 저장
        training_history['episodes'].append(episode + 1)
        training_history['rewards'].append(total_reward)
        
        # 주기적 평가
        if (episode + 1) % eval_interval == 0:
            eval_stats = evaluate_dqn_agent(agent, num_episodes=num_eval_episodes, seed=seed)
            training_history['eval_rewards'].append(eval_stats['average_reward'])
            training_history['eval_win_rates'].append(eval_stats['win_rate'])
            
            train_stats = agent.get_stats()
            print(f"\n에피소드 {episode + 1}/{num_episodes}")
            print(f"  학습 평균 보상: {train_stats['average_reward']:.3f}")
            print(f"  평가 평균 보상: {eval_stats['average_reward']:.3f}")
            print(f"  평가 승률: {eval_stats['win_rate']:.1f}%")
            print(f"  Epsilon: {agent.epsilon:.4f}")
            print(f"  메모리 크기: {len(agent.memory)}")
            print(f"  네트워크 업데이트 수: {train_stats['updates']}")
    
    env.close()
    return agent, training_history


def evaluate_dqn_agent(agent, num_episodes=1000, seed=42):
    """
    DQN 에이전트 평가
    
    Args:
        agent: 평가할 에이전트
        num_episodes: 평가 에피소드 수
        seed: 랜덤 시드
        
    Returns:
        stats: 평가 통계
    """
    env = gym.make("Blackjack-v1")
    
    total_reward = 0
    wins = 0
    losses = 0
    draws = 0
    
    for _ in range(num_episodes):
        observation, info = env.reset()
        episode_reward = 0
        
        while True:
            action = agent.select_action(observation, training=False)
            observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            
            if done:
                break
        
        total_reward += episode_reward
        
        if episode_reward > 0:
            wins += 1
        elif episode_reward < 0:
            losses += 1
        else:
            draws += 1
    
    env.close()
    
    stats = {
        'total_episodes': num_episodes,
        'total_reward': total_reward,
        'average_reward': total_reward / num_episodes,
        'wins': wins,
        'losses': losses,
        'draws': draws,
        'win_rate': (wins / num_episodes) * 100,
        'loss_rate': (losses / num_episodes) * 100,
        'draw_rate': (draws / num_episodes) * 100
    }
    
    return stats
