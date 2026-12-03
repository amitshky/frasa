import csv
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import gymnasium as gym
import rl_zoo3
import rl_zoo3.train
from rl_zoo3.train import train
from sbx import DDPG, DQN, PPO, SAC, TD3, TQC, CrossQ

import frasa_env

matplotlib.use("Agg")


def plot_training_rewards(log_root="logs"):
    """Plot completed episode rewards recorded by Stable-Baselines3 Monitor."""
    monitor_files = list(Path(log_root).rglob("*.monitor.csv"))
    if not monitor_files:
        print(f"No Monitor CSV files found under {log_root}; no reward plot generated.")
        return

    # Monitor files belonging to parallel environments normally share a directory.
    by_directory = {}
    for monitor_file in monitor_files:
        by_directory.setdefault(monitor_file.parent, []).append(monitor_file)

    for directory, files in by_directory.items():
        episodes = []
        for monitor_file in files:
            with monitor_file.open(newline="") as stream:
                first_line = stream.readline()
                if not first_line.startswith("#"):
                    stream.seek(0)
                for row in csv.DictReader(stream):
                    try:
                        episodes.append((float(row["t"]), float(row["r"])))
                    except (KeyError, TypeError, ValueError):
                        continue

        if not episodes:
            continue

        episodes.sort(key=lambda item: item[0])
        rewards = [reward for _, reward in episodes]
        window = min(100, len(rewards))
        averages = [
            sum(rewards[max(0, i - window + 1):i + 1]) /
            len(rewards[max(0, i - window + 1):i + 1])
            for i in range(len(rewards))
        ]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(range(1, len(rewards) + 1), rewards, alpha=0.25, label="Episode reward")
        ax.plot(range(1, len(rewards) + 1), averages, linewidth=2,
                label=f"Moving average ({window} episodes)")
        ax.set(xlabel="Episode", ylabel="Reward", title="FRASA training rewards")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        output = directory / "rewards.png"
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


if __name__ == "__main__":
    try:
        train()
    except KeyboardInterrupt:
        print("\\nTraining interrupted by user.")
    finally:
        plot_training_rewards()
