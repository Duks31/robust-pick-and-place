"""Evaluate a saved SAC model with deterministic and stochastic actions.

Usage:
    python eval_modes.py --model runs/PandaPickAndPlace-v3/her_seed0/final_model.zip \
        --env PandaPickAndPlace-v3 --episodes 100

Deterministic: each action is the mean of the policy's distribution.
Stochastic:    each action is sampled from the policy's distribution, as in training.
"""
import argparse

import gymnasium as gym
import panda_gym  # noqa: F401  (registers the Panda environments)
from stable_baselines3 import SAC


def success_rate(model, env, episodes: int, deterministic: bool, seed: int) -> float:
    wins = 0
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        done = False
        info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        wins += int(info.get("is_success", 0.0) > 0.5)
    return wins / episodes


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--env", default="PandaPickAndPlace-v3")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=50_000)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    env = gym.make(args.env)
    # HER models need the environment at load time to relabel goals.
    model = SAC.load(args.model, env=env, device=args.device)

    det = success_rate(model, env, args.episodes, deterministic=True, seed=args.seed)
    sto = success_rate(model, env, args.episodes, deterministic=False, seed=args.seed)
    print(f"episodes per mode: {args.episodes}")
    print(f"deterministic success rate: {det:.2f}")
    print(f"stochastic    success rate: {sto:.2f}")


if __name__ == "__main__":
    main()