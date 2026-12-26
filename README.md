# Pick-and-place with SAC + HER (panda-gym)

**Goal.** Train a simulated Franka Panda arm to move a cube to a target position from sparse rewards, using Soft Actor-Critic with Hindsight Experience Replay. This was meant as the baseline for a domain-randomization study, which was not started. The project is closed.

**Outcome.** On `PandaPickAndPlace-v3`, one training seed plateaued near 0.4 success. The policy pushes the cube and never lifts it. Why it did not learn to lift was not diagnosed.

## Setup

Python 3.12: `pip install -r requirements.txt`. Keep `gymnasium==1.4.0`.

## Hyperparameters

| Setting | Value |
|---|---|
| Policy | `MultiInputPolicy`, hidden layers 512, 512, 512 |
| Learning rate / batch size / buffer size | 1e-3 / 2048 / 1,000,000 |
| Gamma / tau / entropy coefficient | 0.95 / 0.05 / auto |
| Learning starts | 1000 steps |
| HER | 4 sampled goals, `future` strategy |
| Observation normalization | off, except where noted |

## Results

Success is the fraction of episodes that end with the cube within 5 cm of the goal, using the deterministic policy.

| Task | Setup | Seeds | Steps | Success | Episodes |
|---|---|---|---|---|---|
| Push | SAC + HER | 0, 1, 2 | 100k | 0.82, 0.42, 0.54 | 50 each |
| Push | SAC, no HER | 0, 1, 2 | 100k | 0.08, 0.08, 0.14 | 50 each |
| PickAndPlace | SAC + HER | 0 | 1M | 0.38 | 100 |
| PickAndPlace | SAC + HER, normalized observations | 0 | 1M | 0.34 | 100 |
| PickAndPlace | SAC + HER, separate longer run | 0 | 1.75M | **0.41** | 100 |

![Training success rate against steps for the three 1M+ pick-and-place runs](assets/pickplace_success.png)

*Success during training, where actions include exploration noise, so values differ slightly from the table. Thick lines are averages over 50k-step bins; faint lines are the logged values.*

At 1.75M steps, split by goal height (293 episodes, skipping those already solved at reset):

| Goal | Episodes | Success | Cube lifted |
|---|---|---|---|
| Within 5 cm of the resting height (a push is enough) | 136 | 0.88 | 0% |
| Higher (needs a lift) | 157 | 0.00 | 0% |

| Success: low goal, cube pushed to it | Failure: goal about 12 cm above the cube's resting height |
|---|---|
| ![The arm pushes the cube across the table to the goal](assets/episode_success.gif) | ![The arm hovers above the table and never reaches the cube](assets/episode_fail.gif) |

*1.75M checkpoint, evaluation seeds 5 and 9. The cube and the goal marker are both drawn as green cubes.*

## Limitations

- All pick-and-place results come from one training seed, so variation between seeds is unknown. The Push seeds varied widely, and even the two unnormalized pick-and-place runs, with the same seed and settings, followed different curves.
- With 100 evaluation episodes, the 95% margin is about ±0.10, so the pick-and-place rows above are not clearly different.
- The longer run was planned for 3M steps but was cut off at about 1.86M. Training success was still rising slowly, from about 0.33 at 1M to about 0.42 at the end.
- Simulation only, with fixed cube mass and friction.

## Reproduce the evaluation

Trained models are not in this repository. You need `ckpt_1750000_steps.zip`, or your own checkpoint from `python train_sac_her.py --env PandaPickAndPlace-v3 --steps 3000000 --checkpoint-every 250000`.

```bash
python eval_modes.py --model PATH/TO/ckpt_1750000_steps.zip --episodes 100
python lift_test.py PATH/TO/ckpt_1750000_steps.zip
```

Expected: 0.41 deterministic and 0.43 stochastic from the first command, and the goal-height table from the second. Results can shift by a few episodes between machines. Both took under a minute on a laptop CPU.
