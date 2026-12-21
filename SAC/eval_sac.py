"""Evalúa todos los checkpoints de SAC sin ruido de exploración, con el mismo criterio que TD3:
el mejor es el que tiene el peor episodio más alto. Se corre desde la carpeta que contiene models_sac_propio/."""
import argparse
import glob

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from sac import CONFIG, device, load_latest


@torch.no_grad()
def evaluate(env, policy, episodes):
    returns, lengths = [], []
    for ep in range(episodes):
        env.venv.seed(ep)  # mismos estados iniciales para todos los checkpoints
        obs, done, ep_ret, ep_len = env.reset(), False, 0.0, 0
        while not done:
            _, _, action = policy.sample(torch.as_tensor(obs, dtype=torch.float32, device=device))  # tanh(mu)
            obs, reward, dones, _ = env.step(action.cpu().numpy())
            done = dones[0]
            ep_ret += float(reward[0])
            ep_len += 1
        returns.append(ep_ret)
        lengths.append(ep_len)
    return np.mean(returns), np.min(returns), np.mean(lengths)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=int, default=10)
    args = ap.parse_args()
    if args.episodes < 1:
        ap.error("--episodes debe ser al menos 1")

    files = glob.glob(f"{CONFIG['model_dir']}/policy_*.pth")
    steps = sorted(int(f.split("_")[-1].split(".")[0]) for f in files)
    if not steps:
        ap.error(f"no hay policy_*.pth en {CONFIG['model_dir']}")

    results = []
    for step in steps:
        env, policy, _ = load_latest(DummyVecEnv([lambda: gym.make(CONFIG["env_name"])]), step)
        mean_ret, min_ret, mean_len = evaluate(env, policy, args.episodes)
        env.close()
        results.append((min_ret, mean_ret, step))
        print(f"[Eval] step={step:,} | mean_return={mean_ret:.2f} | min_return={min_ret:.2f} | mean_length={mean_len:.1f}", flush=True)

    min_ret, mean_ret, step = max(results)
    print(f"\n[Mejor] policy_{step}.pth | mean_return={mean_ret:.2f} | min_return={min_ret:.2f}")


if __name__ == "__main__":
    main()
