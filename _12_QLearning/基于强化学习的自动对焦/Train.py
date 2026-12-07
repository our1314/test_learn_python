# ---------- 4. 训练与评估 ----------
import torch
import numpy as np
from .Agent import DQNAgent
from .Environment import SimulatedAutofocusEnv


def train(env, agent, episodes=2000, target_update=10):
    rewards_history = []
    success_history = []

    for ep in range(episodes):
        state = env.reset()
        total_reward = 0.0
        done = False
        step_count = 0
        success = False

        while not done and step_count < env.max_steps:
            action = agent.select_action(state, training=True)
            next_state, reward, done, _ = env.step(action)
            agent.memory.push(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            step_count += 1
            agent.update()

        if ep % target_update == 0:
            agent.sync_target()

        # 判断成功：最终位置在清晰点附近
        final_dist = abs(env.focus_pos - env.true_focus) / env.focal_range
        success = final_dist < 0.02
        rewards_history.append(total_reward)
        success_history.append(1 if success else 0)

        if (ep + 1) % 100 == 0:
            avg_r = np.mean(rewards_history[-100:])
            avg_s = np.mean(success_history[-100:])
            print(f"Episode {ep+1:4d} | Avg Reward (last100): {avg_r:7.2f} | Success Rate: {avg_s:.2%} | Epsilon: {agent.epsilon:.3f}")

    return rewards_history, success_history

def evaluate(env, agent, n_episodes=50):
    """评估阶段：贪心策略，不探索"""
    successes = 0
    distances = []
    steps_list = []

    for _ in range(n_episodes):
        state = env.reset()
        done = False
        step_count = 0
        while not done and step_count < env.max_steps:
            action = agent.select_action(state, training=False)
            state, _, done, _ = env.step(action)
            step_count += 1

        final_dist = abs(env.focus_pos - env.true_focus) / env.focal_range
        distances.append(final_dist)
        steps_list.append(step_count)
        if final_dist < 0.02:
            successes += 1

    print(f"\n评估结果 ({n_episodes} episodes):")
    print(f"  成功率 (距离 < 2%): {successes / n_episodes:.2%}")
    print(f"  平均最终距离误差: {np.mean(distances):.4f}")
    print(f"  平均步数: {np.mean(steps_list):.1f}")
    return successes / n_episodes, np.mean(distances)

# ---------- 运行 ----------
if __name__ == "__main__":
    # 设备选择
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    env = SimulatedAutofocusEnv(image_size=128, max_steps=30)
    agent = DQNAgent(n_actions=5, lr=1e-4, gamma=0.99)

    # 将网络移至设备（简化示例，可扩展）
    agent.policy_net.to(device)
    agent.target_net.to(device)

    rewards, successes = train(env, agent, episodes=1500, target_update=10)
    evaluate(env, agent, n_episodes=100)

    # 保存模型
    torch.save(agent.policy_net.state_dict(), "autofocus_dqn.pth")
    print("模型已保存至 autofocus_dqn.pth")