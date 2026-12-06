"""
Training Pipeline for Intelligent Vehicle Repair Recommendation Q-Learning Agent.

Runs episode-based simulated training, logging learning curves, action distributions,
and TD errors. Saves the trained policy to saved_models/q_table.json.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

# Ensure workspace root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.rl_module.action_space import ACTION_METADATA, ACTIONS
from backend.rl_module.environment import VehicleRepairEnvironment
from backend.rl_module.q_learning import QLearningAgent
from backend.rl_module.state_space import TOTAL_STATES, decode_state

SAVED_MODELS_DIR = Path(__file__).resolve().parent / "saved_models"
DEFAULT_Q_TABLE_PATH = SAVED_MODELS_DIR / "q_table.json"
DEFAULT_METRICS_PATH = SAVED_MODELS_DIR / "training_metrics.json"


def train_q_learning_agent(
    episodes: int = 2500,
    learning_rate: float = 0.1,
    discount_factor: float = 0.95,
    initial_epsilon: float = 1.0,
    min_epsilon: float = 0.01,
    epsilon_decay: float = 0.995,
    seed: int = 42,
    save_models: bool = True,
) -> Dict[str, Any]:
    """
    Executes full episodic training for the Q-Learning agent.
    """
    print("=" * 60)
    print("STARTING Q-LEARNING AGENT TRAINING")
    print(f"Total Discrete States: {TOTAL_STATES}")
    print(f"Action Space Size:     {len(ACTIONS)}")
    print(f"Training Episodes:     {episodes}")
    print(f"Hyperparameters:       alpha={learning_rate}, gamma={discount_factor}, eps_0={initial_epsilon}, eps_min={min_epsilon}, decay={epsilon_decay}")
    print("=" * 60)

    env = VehicleRepairEnvironment(seed=seed)
    agent = QLearningAgent(
        num_states=TOTAL_STATES,
        num_actions=len(ACTIONS),
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        initial_epsilon=initial_epsilon,
        min_epsilon=min_epsilon,
        epsilon_decay=epsilon_decay,
    )

    episode_rewards: List[float] = []
    rolling_avg_rewards: List[float] = []
    epsilon_curve: List[float] = []
    action_counts: Dict[int, int] = {a: 0 for a in ACTIONS}
    window_size = 100

    # 0. Comprehensive State-Action Space Exploration Sweeps
    for sweep in range(25):
        for s_idx in range(TOTAL_STATES):
            s_tuple = decode_state(s_idx)
            for a_id in ACTIONS:
                env.reset(specific_state=s_tuple)
                next_s, r, d, _ = env.step(a_id)
                agent.update(s_idx, a_id, r, next_s, d)

    for ep in range(1, episodes + 1):
        # 1. Reset environment
        state_idx = env.reset()

        # 2. Select action via epsilon-greedy
        action_id = agent.choose_action(state_idx, explore=True)
        action_counts[action_id] += 1

        # 3. Step in environment
        next_state_idx, reward, done, info = env.step(action_id)

        # 4. Update Q-value
        td_error = agent.update(state_idx, action_id, reward, next_state_idx, done)

        # 5. Decay epsilon
        agent.decay_epsilon()

        # Logging
        episode_rewards.append(reward)
        epsilon_curve.append(agent.epsilon)

        current_window = episode_rewards[-window_size:]
        rolling_avg = float(np.mean(current_window))
        rolling_avg_rewards.append(rolling_avg)

        if ep % 500 == 0 or ep == episodes:
            print(
                f"Episode {ep:4d}/{episodes} | "
                f"Reward: {reward:6.2f} | "
                f"Rolling Avg ({window_size} eps): {rolling_avg:6.2f} | "
                f"Epsilon: {agent.epsilon:6.4f} | "
                f"TD Error: {td_error:6.3f}"
            )

    agent.training_episodes = episodes

    # Downsample curves for efficient frontend charting (100 points)
    step_size = max(1, episodes // 100)
    sampled_episodes = list(range(1, episodes + 1, step_size))
    sampled_rewards = [round(rolling_avg_rewards[i - 1], 2) for i in sampled_episodes]
    sampled_epsilons = [round(epsilon_curve[i - 1], 4) for i in sampled_episodes]

    total_actions = sum(action_counts.values())
    action_distribution = {
        ACTION_METADATA[a]["name"]: {
            "count": action_counts[a],
            "percentage": round((action_counts[a] / total_actions) * 100, 1),
        }
        for a in ACTIONS
    }

    metrics = {
        "status": "trained",
        "algorithm": "Tabular Q-Learning",
        "episodes_trained": episodes,
        "initial_reward_avg": round(float(np.mean(episode_rewards[:100])), 2),
        "final_reward_avg": round(float(np.mean(episode_rewards[-100:])), 2),
        "reward_improvement": round(
            float(np.mean(episode_rewards[-100:]) - np.mean(episode_rewards[:100])), 2
        ),
        "final_epsilon": round(agent.epsilon, 4),
        "hyperparameters": {
            "learning_rate": learning_rate,
            "discount_factor": discount_factor,
            "initial_epsilon": initial_epsilon,
            "min_epsilon": min_epsilon,
            "epsilon_decay": epsilon_decay,
        },
        "action_distribution": action_distribution,
        "chart_data": {
            "episodes": sampled_episodes,
            "rolling_avg_rewards": sampled_rewards,
            "epsilon_decay": sampled_epsilons,
        },
    }

    if save_models:
        agent.save(DEFAULT_Q_TABLE_PATH)
        with open(DEFAULT_METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved trained Q-table to: {DEFAULT_Q_TABLE_PATH}")
        print(f"Saved training metrics to: {DEFAULT_METRICS_PATH}")

    print("=" * 60)
    print("TRAINING COMPLETE!")
    print(f"Initial 100-ep Average Reward: {metrics['initial_reward_avg']:.2f}")
    print(f"Final 100-ep Average Reward:   {metrics['final_reward_avg']:.2f}")
    print(f"Net Reward Improvement:        +{metrics['reward_improvement']:.2f}")
    print("=" * 60)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Vehicle Repair Recommendation Q-Learning Agent")
    parser.add_argument("--episodes", type=int, default=2500, help="Number of training episodes")
    parser.add_argument("--lr", type=float, default=0.1, help="Learning rate (alpha)")
    parser.add_argument("--gamma", type=float, default=0.95, help="Discount factor (gamma)")
    parser.add_argument("--eps-decay", type=float, default=0.995, help="Epsilon decay rate")
    args = parser.parse_args()

    train_q_learning_agent(
        episodes=args.episodes,
        learning_rate=args.lr,
        discount_factor=args.gamma,
        epsilon_decay=args.eps_decay,
    )
