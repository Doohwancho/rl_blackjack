"""
랜덤 에이전트: 학습 없이 무작위로 행동하는 에이전트
블랙잭 환경이 제대로 작동하는지 확인하는 용도
"""

import gymnasium as gym
import numpy as np


class RandomAgent:
    """무작위로 Hit(1) 또는 Stick(0)을 선택하는 에이전트"""
    
    def __init__(self, seed=None):
        """
        Args:
            seed: 랜덤 시드 (재현성을 위해)
        """
        self.rng = np.random.default_rng(seed)
    
    def select_action(self, observation=None):
        """
        무작위로 행동 선택
        
        Args:
            observation: 현재 상태 (player_sum, dealer_card, usable_ace) - 랜덤 에이전트는 사용하지 않음
            
        Returns:
            action: 0 (Stick) 또는 1 (Hit)
        """
        # 0 또는 1을 무작위로 선택
        return self.rng.integers(0, 2)
    
    def play_episode(self, env, render=False):
        """
        한 게임(에피소드)을 플레이
        
        Args:
            env: gymnasium 환경
            render: 게임 과정을 출력할지 여부
            
        Returns:
            episode_info: 게임 결과 정보 (reward, steps, final_state)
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
            # 행동 선택
            action = self.select_action(observation)
            
            if render:
                action_name = "Hit" if action == 1 else "Stick"
                print(f"턴 {steps + 1}: {action_name} 선택", end="")
                print()
            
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


def test_random_agent(num_episodes=100, seed=42):
    """
    랜덤 에이전트를 여러 게임에 테스트
    
    Args:
        num_episodes: 플레이할 게임 수
        seed: 랜덤 시드
        
    Returns:
        stats: 통계 정보
    """
    # 환경 생성
    env = gym.make("Blackjack-v1")
    
    # 에이전트 생성
    agent = RandomAgent(seed=seed)
    
    # 통계 수집
    wins = 0
    losses = 0
    draws = 0
    total_reward = 0
    
    print(f"랜덤 에이전트로 {num_episodes}판 플레이 중...")
    
    for episode in range(num_episodes):
        result = agent.play_episode(env, render=False)
        total_reward += result['reward']
        
        reward = result['reward']
        if reward > 0:
            wins += 1
        elif reward < 0:
            losses += 1
        else:
            draws += 1
        
        # 진행 상황 출력 (10판마다)
        if (episode + 1) % 10 == 0:
            print(f"  진행: {episode + 1}/{num_episodes}판 완료")
    
    env.close()
    
    # 통계 계산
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
    print("=" * 50)
    print("랜덤 에이전트 테스트")
    print("=" * 50)
    
    # 1판 플레이 (상세 출력)
    env = gym.make("Blackjack-v1")
    agent = RandomAgent(seed=42)
    agent.play_episode(env, render=True)
    env.close()
    
    print("\n" + "=" * 50)
    
    # 100판 플레이 (통계)
    stats = test_random_agent(num_episodes=100, seed=42)
    
    print("\n" + "=" * 50)
    print("통계 결과")
    print("=" * 50)
    print(f"총 게임 수: {stats['total_episodes']}")
    print(f"승리: {stats['wins']}판 ({stats['win_rate']:.1f}%)")
    print(f"패배: {stats['losses']}판 ({stats['loss_rate']:.1f}%)")
    print(f"무승부: {stats['draws']}판 ({stats['draw_rate']:.1f}%)")
    print(f"총 보상: {stats['total_reward']:.2f}")
    print(f"평균 보상: {stats['average_reward']:.2f}")
    print("=" * 50)

