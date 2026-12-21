"""SAC + HER training for panda-gym manipulation tasks.

Usage:
    python train_sac_her.py --env PandaPush-v3 --steps 1000000 --seed 0
    python train_sac_her.py --env PandaPush-v3 --steps 20000 --seed 0 --eval-episodes 20   # smoke test
    python train_sac_her.py --env PandaPickAndPlace-v3 --steps 1000000 --normalize         # obs normalization test

Writes TensorBoard logs, the final model, VecNormalize statistics (if --normalize)
and a JSON summary under runs/<env>/<her|noher>[_norm]_seed<seed>/.
Success rate (info["is_success"]) is the reported metric, not episode reward.
"""
import argparse
import json
import os
import random

import gymnasium as gym
import numpy as np
import panda_gym  # noqa: F401  (registers the Panda environments)
import torch
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.buffers import DictReplayBuffer
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_obs(obs: dict, rms: dict, clip: float = 10.0, eps: float = 1e-8) -> dict:
    """Apply the training env's running mean/std to a single (unbatched) dict observation."""
    out = {}
    for key, value in obs.items():
        stats = rms[key]
        out[key] = np.clip((value - stats.mean) / np.sqrt(stats.var + eps), -clip, clip)
    return out


def success_rate(model, env, n_episodes: int, seed: int, rms: dict | None = None) -> float:
    """Deterministic policy on fresh episodes; fraction ending with is_success == True."""
    wins = 0
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + 10_000 + ep)
        done = False
        info = {}
        while not done:
            model_obs = normalize_obs(obs, rms) if rms is not None else obs
            action, _ = model.predict(model_obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        wins += int(info.get("is_success", 0.0) > 0.5)
    return wins / n_episodes


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="PandaPush-v3")
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-her", action="store_true",
                   help="Baseline: standard dictionary replay buffer, no hindsight relabelling.")
    p.add_argument("--normalize", action="store_true",
                   help="Normalize observations with running mean/std (VecNormalize).")
    args = p.parse_args()

    set_seed(args.seed)
    tag = "noher" if args.no_her else "her"
    if args.normalize:
        tag += "_norm"
    run_dir = os.path.join("runs", args.env, f"{tag}_seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)

    raw_train_env = gym.make(args.env)
    raw_train_env.reset(seed=args.seed)
    eval_env = gym.make(args.env)

    if args.normalize:
        # VecNormalize wraps the training env only: it normalizes observations and keeps
        # the reward unscaled, so the sparse -1/0 signal is unchanged.
        train_env = VecNormalize(DummyVecEnv([lambda: raw_train_env]),
                                 norm_obs=True, norm_reward=False, clip_obs=10.0)
    else:
        train_env = raw_train_env

    # Hyperparameters follow the rl-baselines3-zoo settings for the Panda tasks.
    # Verify against the repo before a long run.
    if args.no_her:
        buffer_kwargs = dict(replay_buffer_class=DictReplayBuffer)
    else:
        buffer_kwargs = dict(
            replay_buffer_class=HerReplayBuffer,
            replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
        )

    model = SAC(
        "MultiInputPolicy",
        train_env,
        **buffer_kwargs,
        learning_rate=1e-3,
        batch_size=2048,
        buffer_size=1_000_000,
        learning_starts=1000,
        gamma=0.95,
        tau=0.05,
        policy_kwargs=dict(net_arch=[512, 512, 512]),
        tensorboard_log=os.path.join(run_dir, "tb"),
        seed=args.seed,
        device=args.device,
        verbose=1,
    )

    model.learn(total_timesteps=args.steps, tb_log_name="sac_her")
    model_path = os.path.join(run_dir, "final_model")
    model.save(model_path)

    rms = None
    if args.normalize:
        # Freeze the statistics learned during training and save them next to the model,
        # because a policy trained on normalized inputs cannot run without them.
        rms = train_env.obs_rms
        train_env.save(os.path.join(run_dir, "vecnormalize.pkl"))

    rate = success_rate(model, eval_env, args.eval_episodes, args.seed, rms=rms)
    summary = {
        "env": args.env,
        "seed": args.seed,
        "train_steps": args.steps,
        "her": not args.no_her,
        "normalize": args.normalize,
        "eval_episodes": args.eval_episodes,
        "success_rate": rate,
        "model_path": model_path + ".zip",
    }
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()