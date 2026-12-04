import csv
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import gymnasium as gym
import rl_zoo3
import rl_zoo3.train
from rl_zoo3.train import train
from sbx import DDPG, DQN, PPO, SAC, TD3, TQC, CrossQ
from rl_zoo3.exp_manager import ExperimentManager
from stable_baselines3.common.logger import configure

import frasa_env

matplotlib.use("Agg")


def plot_training_rewards(log_dir):
    """Plot rewards from the current training run only."""
    log_dir = Path(log_dir)

    monitor_files = list(log_dir.glob("*.monitor.csv"))

    if not monitor_files:
        print(f"No Monitor CSV files found in {log_dir}")
        return

    episodes = []

    for monitor_file in monitor_files:
        with monitor_file.open(newline="") as stream:
            first_line = stream.readline()
            if not first_line.startswith("#"):
                stream.seek(0)

            for row in csv.DictReader(stream):
                try:
                    episodes.append({
                        "time": float(row["t"]),
                        "reward": float(row["r"]),
                        "length": int(row["l"]),
                    })
                except (KeyError, TypeError, ValueError):
                    continue

    if not episodes:
        print("No completed episodes found.")
        return

    episodes.sort(key=lambda item: item["time"])

    rewards = [ep["reward"] for ep in episodes]

    # Cumulative completed environment timesteps
    timesteps = []
    total_steps = 0

    for ep in episodes:
        total_steps += ep["length"]
        timesteps.append(total_steps)

    window = min(100, len(rewards))

    averages = [
        sum(rewards[max(0, i - window + 1):i + 1]) /
        len(rewards[max(0, i - window + 1):i + 1])
        for i in range(len(rewards))
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(timesteps, rewards, alpha=0.25, label="Episode reward")
    ax.plot(timesteps, averages, linewidth=2,
            label=f"Moving average ({window} episodes)")

    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Reward")
    ax.set_title("FRASA training rewards")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    output = log_dir / "rewards.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)

    print(f"Reward plot saved to: {output}")


gym.register_envs(frasa_env)

rl_zoo3.ALGOS["ddpg"] = DDPG
rl_zoo3.ALGOS["dqn"] = DQN
# See SBX readme to use DroQ configuration
# rl_zoo3.ALGOS["droq"] = DroQ
rl_zoo3.ALGOS["sac"] = SAC
rl_zoo3.ALGOS["ppo"] = PPO
rl_zoo3.ALGOS["td3"] = TD3
rl_zoo3.ALGOS["tqc"] = TQC
rl_zoo3.ALGOS["crossq"] = CrossQ
rl_zoo3.train.ALGOS = rl_zoo3.ALGOS
rl_zoo3.exp_manager.ALGOS = rl_zoo3.ALGOS


original_learn = ExperimentManager.learn


def learn_with_reward_plot(self, model):
    # Enable CSV and terminal logging
    new_logger = configure(
        str(self.save_path),
        ["stdout", "csv", "json"]
    )
    model.set_logger(new_logger)

    try:
        return original_learn(self, model)
    finally:
        plot_training_rewards(self.save_path)


ExperimentManager.learn = learn_with_reward_plot


if __name__ == "__main__":
    train()
