import gymnasium as gym
import panda_gym  # noqa: F401
import imageio.v2 as imageio
from stable_baselines3 import SAC

CKPT = "/home/chidubem/code/robust-pick-and-place/runs/kaggle/results_checkpoints/runs/PandaPickAndPlace-v3/her_seed0/checkpoints/ckpt_1750000_steps.zip"
N_EPISODES = 10
OUT_DIR = "episodes"

import os
os.makedirs(OUT_DIR, exist_ok=True)

env = gym.make("PandaPickAndPlace-v3", render_mode="rgb_array")
model = SAC.load(CKPT, env=env)

results = []
for ep in range(N_EPISODES):
    frames = []
    obs, info = env.reset(seed=ep)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        frames.append(env.render())
        done = terminated or truncated

    success = bool(info["is_success"])
    results.append(success)
    label = "success" if success else "fail"
    path = os.path.join(OUT_DIR, f"ep{ep:02d}_{label}.mp4")
    imageio.mimsave(path, frames, fps=10)  # slower playback so you can follow the grasp
    print(f"episode {ep}: {label} -> {path}")

print(f"\nsuccess rate over {N_EPISODES} episodes: {sum(results) / N_EPISODES:.2f}")
env.close()