# Step 3: SARSA

State-Action-Reward-State-Action 의 약자

step2. Q-learning과 다른점은, $Q(S', A')$를 구하는데, $A'$가 $\max$가 아님

Q러닝은 Off-Policy (내가 실제로 한 행동과 상관없이 **'최고의 예상 행동'**을 기준으로 학습함). SARSA는 On-Policy (내가 **'다음 실제로 할 행동'**을 기준으로 학습함).

이 다른점이, agent가 어떻게 학습 데이터를 활용하는지 갈리는 지점이고, policy의 스타일 차이임

- **Q-Learning**: 더 공격적인 정책 학습 가능
- **SARSA**: 더 보수적이고 안전한 정책 학습

나중에 DQN 같은 딥러닝 기반 강화학습할 때 정책분류하는 개념이 쓰임 

