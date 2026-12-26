"""Does the policy lift the cube, or only solve goals reachable by pushing?

Usage: python lift_test.py PATH/TO/ckpt_1750000_steps.zip [episodes]
"""
import sys

import gymnasium as gym
import numpy as np
import panda_gym  # noqa: F401  (registers the environments)
from stable_baselines3 import SAC

THRESHOLD = 0.05  # success distance used by panda-gym
REST_Z = 0.02     # height of the cube's centre when it sits on the table

path = sys.argv[1]
episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 300

env = gym.make("PandaPickAndPlace-v3")
model = SAC.load(path, env=env)

rows = []
for ep in range(episodes):
    obs, _ = env.reset(seed=20_000 + ep)
    goal = obs["desired_goal"].copy()
    if np.linalg.norm(obs["achieved_goal"] - goal) < THRESHOLD:
        continue  # already solved at reset, so it says nothing about the policy
    lift, success, done = 0.0, False, False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        lift = max(lift, obs["achieved_goal"][2] - REST_Z)
        success = bool(info["is_success"])
        done = terminated or truncated
    gripper = obs["observation"][:3]
    rows.append((
        goal[2] - REST_Z >= THRESHOLD,              # goal needs a lift
        success,
        lift > 0.03,                                # cube clearly left the table
        np.linalg.norm(gripper - goal) < THRESHOLD, # gripper ended at the goal
    ))
env.close()

data = np.array(rows, dtype=bool)
print(f"{len(data)} episodes counted, overall success {data[:, 1].mean():.2f}")
for name, mask in [("low goals (push is enough)", ~data[:, 0]),
                   ("high goals (lift needed)", data[:, 0])]:
    d = data[mask]
    print(f"{name}: n={len(d)}, success={d[:, 1].mean():.2f}, cube lifted={d[:, 2].mean():.2f}")
    failed = d[~d[:, 1]]
    if len(failed):
        print(f"   failures: {len(failed)}, gripper ended at goal without solving={failed[:, 3].mean():.2f}")