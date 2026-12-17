# LunarLander - Sebastian Petersson

My goal was to train **one model that could outperform my original PPO model in both calm air and moderate wind**, which I made as a baseline reference at the start of the project. One early decision I made was to train my agents in a mixed wind environment, in hopes that they would generalize better across both calm and moderate wind settings. I therefore made the wind change randomly between episodes with a (to begin with) 50/50 chance for calm or moderate wind. I set up an initial goal of scoring 200 or better in 95%, because that seemed to be the common goal for other projects, but I later set another goal to get an average of 260 in every wind condition to see if it could be reached.

I also wanted to try lots of different methods for this experiment, which led to 9 different experiments in total. I tried them in the following order:

1. Tuning the PPO with Particle Swarm Optimization (PSO)
2. Giving the model four observations at once
3. Doubling the number of training steps (from about 1M to 2M)
4. Having the wind strength gradually increase throughout the training episodes
5. Gradually lowering the learning rate
6. Raising the chance of moderate wind from 50% to 70 % in the final training stage
7. Including the previous observation and action, almost like a small memory bank
8. Giving PPO memory with an LSTM
9. Lowering the LSTM model's learning rate to 0.0003 (Experiment 8 was run with my PSO-optimized settings)

My final model improved its average score by **28.56 points in calm air** and **22.51 points in moderate wind**. I reached my goal of improving both averages, although I still had trouble getting the lander down in time on some windy runs.

## My final model in action

I chose the feedforward PPO model from **experiment 6**. I trained it in calm air first, then gradually increased the wind strength. In the last stage, each new episode had a **70% chance of moderate wind**.

These are the first three seeds from my final test. Each column shows the same starting terrain with and without wind. All six clips use the same trained model.

| Seed 80000 | Seed 80001 | Seed 80002 |
|:---:|:---:|:---:|
| ![Final PPO, Seed 80000, calm test](assets/wind-study/final_80000_calm.gif)<br>**Calm** · 280.7 | ![Final PPO, Seed 80001, calm test](assets/wind-study/final_80001_calm.gif)<br>**Calm** · 304.0 | ![Final PPO, Seed 80002, calm test](assets/wind-study/final_80002_calm.gif)<br>**Calm** · 293.7 |
| ![Final PPO, Seed 80000, moderate wind test](assets/wind-study/final_80000_moderate.gif)<br>**Moderate wind** · 143.2 | ![Final PPO, Seed 80001, moderate wind test](assets/wind-study/final_80001_moderate.gif)<br>**Moderate wind** · 314.9 | ![Final PPO, Seed 80002, moderate wind test](assets/wind-study/final_80002_moderate.gif)<br>**Moderate wind** · 304.0 |

On seed 80000 the lander ran out of time after 1,000 steps in the wind. On the next two seeds it actually scored higher with wind than without it.

## Where I started

I first trained three versions of PPO to see how much the training conditions mattered. One only practiced in calm air, one always had moderate wind, and one had a 50/50 chance of either. I tested all three on the same terrain here, using episode seed 10000. These were trained for approimately 1M steps.

| Trained in calm air | Trained in moderate wind | Trained in both |
|:---:|:---:|:---:|
| ![Trained in calm air, calm test](assets/wind-study/calm_trained_calm.gif)<br>**Calm** · 245.6 | ![Trained in moderate wind, calm test](assets/wind-study/moderate_trained_calm.gif)<br>**Calm** · 256.7 | ![Trained in both, calm test](assets/wind-study/mixed_trained_calm.gif)<br>**Calm** · 217.0 |
| ![Trained in calm air, moderate wind test](assets/wind-study/calm_trained_moderate.gif)<br>**Moderate wind** · 108.7 | ![Trained in moderate wind, moderate wind test](assets/wind-study/moderate_trained_moderate.gif)<br>**Moderate wind** · 210.2 | ![Trained in both, moderate wind test](assets/wind-study/mixed_trained_moderate.gif)<br>**Moderate wind** · 216.8 |

On this terrain, turning on the wind dropped the calm-trained model’s score from 245.6 to 108.7. The mixed model scored about 217 in both clips. Over the full test, training only in wind gave the highest average in wind. I still decided to build on mixed training because it produced the single model with the best score in its weaker condition, and also because it was my initial plan and main focus for the project.

[First wind comparison](EXPERIMENTS.md#full-wind-comparison) · [Final results](#final-results) · [Run my model](#run-my-model)

## How the model works

I used **Proximal Policy Optimization (PPO)** in PyTorch. The lander gets eight inputs describing its position, velocity, angle, rotation speed and whether each leg is touching the ground. It has no direct measurement of the wind, so it has to react to how it moves.

```text
         Inputs    Hidden layers    Output
Actor       8    →    64 → 64    →  4 action scores
Critic      8    →    64 → 64    →  1 estimate of future reward
```

The **actor** decides whether to do nothing or fire the left, main or right engine. The **critic** estimates how much reward the lander can still earn. During training, PPO uses that estimate to work out which actions went better or worse than expected. PPO also clips its training objective to discourage large changes in the actor’s decisions after a single update.

I used two separate networks with Tanh activation functions. I trained in 16 environments in parallel for about 2 million steps. My final model came from training seed `0` at step 1,867,776.

[Model code](src/lunar_rl/agents/ppo.py) · [Training loop](src/lunar_rl/train_ppo.py) · [Final settings](results/curves/test_ppo_mixed_curriculum_70/config.yaml)

## What I tried

I trained each setup with three different seeds (`0`, `16` and `32`). To keep a high calm score from hiding a poor wind score, I used the **lower of the two averages** to compare models. For example, a model averaging 270 in calm air and 210 in wind got a comparison score of 210. Each experiment had its own comparison model and test episodes, so the gains in the table don’t add up to the final improvement.

| Experiment | What I changed | What I learned |
|---:|:---|:---|
| 1 | Used particle swarm optimization to tune the learning rate and exploration bonus | This gave the largest average improvement, about 30 points. |
| 2 | Gave the model four observations at once | It scored worse on all three training seeds. |
| 3 | Doubled the training budget to about 2 million steps | Two seeds improved and one kept its earlier best model. |
| 4 | Started in calm air and added stronger wind in stages | Calm scores improved, but the average gain in the weaker condition was small. |
| 5 | Gradually lowered the learning rate | The results varied a lot between seeds and averaged out to almost no change. |
| **6** | **Raised the chance of wind in the last stage from 50% to 70%** | **Wind scores improved by 7.12 points on average. I chose this version.** |
| 7 | Added the previous observation and action | Some landings were faster, but fewer windy runs scored 200 or more. |
| 8 | Tried recurrent PPO with an LSTM | Giving the model memory sounded useful for wind, but it performed worse on all three seeds. |
| 9 | Lowered the LSTM learning rate to `0.0003` | Only one of 600 test episodes reached 200 points. |

Experiment 6 was a trade-off. Compared with experiment 4, it gained about 7 points in wind and lost about 6 in calm air. I chose it because wind was still the weaker condition, and my objective was still to make a model that could handle mixed winds evenly. Most of the gain came from one training seed, so I wanted to see how the saved model would do on new episodes.

[Detailed results for all nine experiments](EXPERIMENTS.md#nine-mixed-wind-experiments) · [How to repeat the experiments](EXPERIMENTS.md#reproduce-the-experiments)

## Final results

Before the final test, I picked the version of each model with the highest score in its weaker condition on validation episodes. I then gave both models the same 100 new episode seeds (`80000–80099`) in each condition. I kept the original game rewards and always picked the action with the highest probability.

My personal targets were an average of **at least 260 points** and **at least 95 out of 100 episodes scoring 200 or more** in each condition.

| Condition | Model | Average score | Scored 200+ | Timeouts | Average steps |
|:---|:---|---:|---:|---:|---:|
| Calm | Original mixed PPO | 242.24 | 96/100 | 4 | 390 |
| Calm | **Final PPO** | **270.80** | **99/100** | **0** | **260** |
| Moderate wind | Original mixed PPO | 219.17 | 82/100 | 6 | 410 |
| Moderate wind | **Final PPO** | **241.68** | **84/100** | 8 | **352** |

The final model beat my original model on **99 of the 100 calm episodes** and **76 of the 100 windy episodes**. It met both of my targets in calm air. In wind, the average improved quite a bit, but only two more runs reached 200 points. My final model did not reach an average score of 260 in moderate winds, but I am still fairly content with the results.

The biggest issue I'd look at next is timeouts. In moderate wind, 8 of the 16 runs below 200 points hit the time limit. Even though the final model took fewer steps on average, it ran out of time more often than my original model.

[Checkpoint selection](results/eval/mixed_final_80000/selection.json) · [Score summary](results/eval/mixed_final_80000/summary.csv) · [Calm episodes](results/eval/mixed_final_80000/test_ppo_mixed_curriculum_70/seed_0_calm.csv) · [Windy episodes](results/eval/mixed_final_80000/test_ppo_mixed_curriculum_70/seed_0_moderate.csv)

## Run my model

Put `LunarLander-PPO.pt` in the same folder as this README. The model file comes separately. With uv installed, run these commands in PowerShell to replay all 200 tests and check the scores.

```powershell
uv sync --locked --python 3.11
& '.\.venv\Scripts\python.exe' -X utf8 mixed_report.py verify .\LunarLander-PPO.pt
```

## Credits and AI use

I started with [Andrés’s LunarLander project](https://github.com/andresbxa/lunar-lander-rl) as a base under the [MIT license](LICENSE). I adapted the training and testing code for different wind conditions and used [TorchSwarm](https://github.com/rohanmohapatra/torchswarm) to tune the model.

I used ChatGPT and Codex to help plan experiments, partially write and debug code, run the tests, make a full summary of my experiments and decisions in EXPERIMENTS.md and some layout fixes for my README.md
