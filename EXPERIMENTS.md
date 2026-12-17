# LunarLander experiment notes

[Back to the README and GIFs](README.md) · [Nine experiments](#nine-mixed-wind-experiments) · [Reproduce training](#reproduce-the-experiments) · [Credits and AI use](README.md#credits-and-ai-use)

## Final confirmation

I defined success as a mean return of at least **260** and at least **95 of 100** episodes scoring **200 or more** in **each** wind with the same checkpoint. A timeout means the episode reached the 1,000-step limit.

| Wind | Policy | Mean return | Scores ≥200 | Timeouts | Mean steps |
|:---|:---|---:|---:|---:|---:|
| Calm | Original mixed | 242.24 | 96/100 | 4 | 389.8 |
| Calm | **Selected PPO** | **270.80** | **99/100** | **0** | **260.1** |
| Moderate | Original mixed | 219.17 | 82/100 | 6 | 410.1 |
| Moderate | **Selected PPO** | **241.68** | **84/100** | 8 | **352.3** |

Both policies faced episode seeds `80000–80099` with deterministic actions and the original reward. The selected policy scored higher on 76 of the 100 matched moderate episodes. Its median return was 262.31, but eight timeouts accounted for half of its 16 scores below 200. On the 69 moderate episodes where both policies reached 200, the selected policy averaged 292 steps compared with 380 for the baseline.

I chose the configuration using development comparisons. I then ranked training seeds by their lower validation mean and locked both files before the final test. The original mixed policy was [seed 16 at step 1,015,808](results/curves/full_ppo_mixed/seed_16.csv), with a validation score of 244.98. The submitted policy was [seed 0 at step 1,867,776](results/curves/test_ppo_mixed_curriculum_70/seed_0.csv), with 267.37. The final comparison measures the combined effect of tuning, training budget, curriculum and checkpoint choice. The individual experiments below isolate each change more closely.

[Locked hashes](results/eval/mixed_final_80000/selection.json) · [Final summary](results/eval/mixed_final_80000/summary.csv) · [Calm episodes](results/eval/mixed_final_80000/test_ppo_mixed_curriculum_70/seed_0_calm.csv) · [Moderate episodes](results/eval/mixed_final_80000/test_ppo_mixed_curriculum_70/seed_0_moderate.csv)

## Run the submitted model

Place the separately supplied **`LunarLander-PPO.pt`** in the project root. From the project root, run the following in PowerShell with uv and Python 3.11. The verification command checks the file hash, replays all 200 selected-policy episodes and compares the results with the stored rows. It leaves the original files unchanged.

```powershell
uv sync --locked --python 3.11
& '.\.venv\Scripts\python.exe' -X utf8 mixed_report.py verify .\LunarLander-PPO.pt
```

The file contains PyTorch weights, configuration and input/output dimensions. To use it in another evaluation loop, load the checkpoint with the project's [PPO agent](src/lunar_rl/agents/ppo.py). This policy uses the eight standard observations and four discrete actions, without observation history or recurrent state.

```python
from lunar_rl.agents import load_agent
from lunar_rl.envs import make_env

agent = load_agent("ppo", "LunarLander-PPO.pt")
env = make_env(enable_wind=True, wind_power=10.0, turbulence_power=1.0)
obs, _ = env.reset(seed=80000)
total = 0.0
while True:
    obs, reward, terminated, truncated, _ = env.step(agent.act(obs, deterministic=True))
    total += reward
    if terminated or truncated:
        break
env.close()
print(round(total, 2))  # 143.23 on the recorded setup
```

## Experiment setup

I used the custom PyTorch PPO implementation from the upstream project. Calm episodes had wind disabled. Moderate episodes used `wind_power=10.0` and `turbulence_power=1.0`. Standard mixed training chose between the two conditions with equal probability at each episode reset. The curriculum experiment varied the training conditions over time. [Wind wrapper](src/lunar_rl/envs.py)

The actor outputs probabilities for the four engine actions. The critic estimates the expected discounted return. During training I sampled actions, estimated advantages from rewards and critic predictions, then updated both networks. PPO clips the policy objective to limit the incentive for large changes in action probabilities. At a timeout, the critic estimates the remaining value from the last observation before the environment resets. For evaluation I always chose the highest-probability action. [PPO implementation](src/lunar_rl/agents/ppo.py) · [Training loop](src/lunar_rl/train_ppo.py)

For the full wind comparison, each group used training seeds `0`, `16`, and `32`, a learning rate of `0.0003`, and 1,015,808 environment steps per run. PPO collected 1,024 steps in each of 16 environments per update, for 62 updates per run. [Baseline run config](results/curves/full_ppo_moderate/config.yaml)

I adapted the validator to run both wind conditions every 32,768 steps on the same 10 episode seeds per condition (`1000–1009`). For each run, `best_model.pt` is the checkpoint that maximized the lower of the two mean returns. The validator logs each wind's scores separately in the learning-curve CSV and TensorBoard. [Validator](src/lunar_rl/validation.py)

## Protocol for the mixed-wind model

- **Training.** I used seeds `0`, `16`, and `32`. The original budget was 1,015,808 steps per seed (62 PPO updates). I doubled it to 2,031,616 steps (124 updates) for the extended training and curriculum runs.
- **Checkpoint selection.** Evaluate on validation episode seeds `1000–1009` in both conditions. For each training run, keep the checkpoint that maximizes the lower of its calm and moderate validation means.
- **Model comparison.** Use the same 100 episode seeds in each wind for every checkpoint in a comparison. Evaluate with deterministic actions and Gymnasium's original reward. Report the mean return, share of episodes scoring at least 200, and timeout rate for each wind and training seed. Calculate the lower of the two test means for each checkpoint and compare those scores by matched training seed.

| Comparison | Episode seeds |
|:---|:---|
| Original wind comparison and upstream reference runs | `10000–10099` |
| Moderate-only learning rate | `20000–20099` |
| Moderate-only particle swarm optimization (PSO) and earlier baselines | `30000–30099` |
| Mixed-wind learning rate | `40000–40099` |
| Touchdown penalty | `50000–50099` |
| Network size | `60000–60099` |
| Mixed-wind PSO | `70000–70099` |
| Four-observation stacking | `90000–90099` |
| Double training budget | `100000–100099` |
| Curriculum learning | `110000–110099` |
| Linear learning-rate decay | `120000–120099` |
| 70% wind in the last curriculum stage | `130000–130099` |
| Previous observation and action | `140000–140099` |
| Recurrent PPO | `150000–150099` |
| Lower recurrent learning rate | `160000–160099` |
| **Final confirmation only** | **`80000–80099`** |

The development blocks informed my choice of configuration. Within the selected configuration and the original mixed baseline, I then chose one checkpoint apiece by validation alone. I recorded both choices and their SHA-256 hashes in the [selection file](results/eval/mixed_final_80000/selection.json) before opening the final block. I interpret changes within each block because the episodes differ across blocks.

## Smoke tests and pilot

I started with 1,024-step smoke tests for the original PPO and DQN trainers. The DQN check used the upstream code and is included here only as a historical result. I then used two short PPO runs to check mixed-wind resets and validation in both winds. In the dual-validation smoke test, the lower mean peaked at step 0, and the initial checkpoint was kept. [PPO smoke test](results/curves/smoke_ppo/seed_0.csv) · [DQN smoke test](results/curves/smoke_dqn/seed_0.csv) · [Mixed-wind smoke test](results/curves/smoke_ppo_mixed/seed_0.csv) · [Dual-validation smoke test](results/curves/smoke_ppo_dual_validation/seed_0.csv)

The pilot used seed `0` and 163,840 steps per group. The best validation scores under the lower-mean rule were **−177.9** for calm-only, **−87.6** for moderate-only, and **11.8** for mixed training. The mixed run fell back to **−144.7** by the final update. The short, single-seed pilot showed why checkpoint selection and a longer comparison across several seeds mattered. [Calm pilot](results/curves/trial_ppo_calm/seed_0.csv) · [Moderate pilot](results/curves/trial_ppo_moderate/seed_0.csv) · [Mixed pilot](results/curves/trial_ppo_mixed/seed_0.csv)

## Full wind comparison

Each of the nine saved checkpoints played 100 episodes per test condition, with deterministic actions and the same held-out episode seeds (`10000–10099`). For both validation and test, I took the lower of each checkpoint's mean returns in the two winds, then averaged those scores across the three training seeds. The spread in the last column is the sample standard deviation across training seeds.

| Training wind | Validation lower mean | Calm test mean | Moderate-wind test mean | Test lower mean ± SD |
|:---|---:|---:|---:|---:|
| Calm only | **234.4** | **239.9** | 191.3 | 191.3 ± 11.8 |
| Moderate only | 221.9 | 228.0 | **206.6** | **206.6 ± 10.0** |
| Mixed | 216.3 | 228.8 | 198.3 | 198.3 ± 24.4 |

Calm-only training led on validation. Moderate-only training led on the held-out lower-mean metric and was the only group to average at least +200 in both test conditions. Mixed training produced the highest-scoring individual checkpoint on that metric. Its seed 16 checkpoint averaged 244.5 in calm and 225.7 in moderate wind.

Per-episode returns and summaries are available for each group. [Calm-only results](results/eval/full_ppo_holdout/calm/) · [Moderate-only results](results/eval/full_ppo_holdout/moderate/) · [Mixed results](results/eval/full_ppo_holdout/mixed/)

## Learning-rate follow-up

I tested the upstream ablation's higher learning rate, `0.001`, on moderate-only training. I used the same three training seeds, step budget, and validation rule as the `0.0003` run. The higher rate improved the mean validation score from 221.9 to 225.5. [Upstream ablation](results/ablations.csv) · [Follow-up config and validation curves](results/curves/tune_ppo_moderate_lr_1e-3/)

I evaluated both sets of checkpoints on fresh episode seeds `20000–20099`, using 100 episodes per condition. For each training seed, the table compares the lower of its two test means.

| Training seed | LR `0.0003` | LR `0.001` | Paired change |
|---:|---:|---:|---:|
| 0 | 202.9 | 208.7 | +5.8 |
| 16 | 204.6 | 216.7 | +12.1 |
| 32 | 194.6 | 207.2 | +12.6 |
| **Mean** | **200.7** | **210.9** | **+10.2** |

Moderate wind set the lower score for all six checkpoints. The higher rate also raised the calm mean from 226.2 to 233.1, and all three tuned checkpoints averaged at least +200 in both winds. The follow-up covers moderate-only training at this training budget. [Baseline test results](results/eval/lr_holdout_20000/full_ppo_moderate/summary.csv) · [Higher learning-rate test results](results/eval/lr_holdout_20000/tune_ppo_moderate_lr_1e-3/summary.csv)

## Particle swarm optimization

I used TorchSwarm to search the learning rate and entropy coefficient for the `64×64` moderate-only PPO. The search used four particles over two rounds and trained seven distinct configurations on seed `0` for 524,288 steps each. The winning settings were learning rate **0.0009912** and entropy coefficient **0.0075531**. Its lower validation mean was **213.7**, compared with **141.1** for the starting settings at the same budget. [Search script](tune_pso.py) · [Starting-settings curve](results/curves/pso_e7b978df_r1_p1/seed_0.csv) · [Winning screening run](results/curves/pso_e7b978df_r2_p1/)

I retrained the winning settings for the full budget on seeds `0`, `16`, and `32`. To place the result alongside the earlier experiments, I evaluated all five full-length groups on the same episode seeds `30000–30099`. [Full comparison files](results/eval/shared_holdout_30000/)

| PPO training setup | Calm mean | Moderate-wind mean | Lower mean ± SD |
|:---|---:|---:|---:|
| Moderate, PSO-tuned | 233.9 | **205.9** | **205.9 ± 29.9** |
| Moderate, LR `0.001` | 231.5 | 204.1 | 204.1 ± 21.1 |
| Mixed, LR `0.0003` | 229.3 | 202.4 | 202.4 ± 25.3 |
| Moderate, LR `0.0003` | 221.5 | 199.4 | 199.4 ± 9.8 |
| Calm, LR `0.0003` | **241.8** | 190.1 | 190.1 ± 12.7 |

The PSO settings led the group ranking by **1.8 points** over fixed LR `0.001`. The paired changes were **−38.7**, **−4.9**, and **+49.0** for seeds 0, 16, and 32. Seed 32 was the strongest individual checkpoint in this comparison with **251.4 in calm and 229.4 in moderate wind**. The averaging result depended on the gain from that seed. [PSO confirmation curves](results/curves/confirm_pso_moderate/) · [PSO test summary](results/eval/shared_holdout_30000/confirm_pso_moderate/summary.csv)

## Comparison with Andrés

I evaluated both tuned moderate-only groups on the upstream episode seeds `10000–10099`. Andrés's custom PPO averaged **260.4 in calm and 194.3 in moderate wind**. My fixed-LR `0.001` group averaged **245.8 and 214.2**, and the PSO group averaged **235.1 and 214.9**. The tuned runs gained about 20 points in moderate wind over the upstream PPO. This comparison matches episode seeds and wind settings. The training seeds and checkpoint selection rules differ. [Upstream wind sweep](https://github.com/andresbxa/lunar-lander-rl#robustness-to-wind) · [My matched evaluation](results/eval/andres_benchmark_10000/)

### Reproducing the higher learning rate in calm conditions

I also repeated Andrés's calm-only `64×64` PPO run with learning rate `0.001`, training seed `2` and checkpoint selection based on calm validation alone. On episodes `10000–10099`, both checkpoints scored at least 200 in all 100 calm episodes. The upstream checkpoint averaged **278.5** in 242.9 steps. Mine averaged **268.9** in 268.2 steps. Their validation curves agreed at step 0 and diverged by step 32,768. The cause remains uncertain.

My reproduced checkpoint averaged **206.2** in moderate wind, with 78 of 100 scores at least 200 and two timeouts. This gives me a reference for calm landing efficiency with the original reward. [Upstream results](results/ablations.csv) · [Upstream curve](results/curves/ppo_lr_1e-3/seed_2.csv) · [Reproduction curve](results/curves/repro_andres_best_ppo/seed_2.csv) · [Reproduction scores](results/eval/repro_andres_best_ppo/summary.csv)

## Mixed-wind follow-ups

I used a fresh episode block for each comparison. Within a block, both configurations used the same training seeds and test episodes. The lower mean is calculated for each checkpoint first, then averaged across the three training seeds. The table shows the sample standard deviation across those seeds.

| Episode block | Mixed-wind PPO setup | Calm mean | Moderate-wind mean | Lower mean ± SD | Moderate episodes ≥200 | Moderate timeouts |
|:---|:---|---:|---:|---:|---:|---:|
| `40000–40099` | LR `0.0003` | 225.1 | 208.4 | 208.4 ± 20.1 | 80.0% | 4.7% |
| `40000–40099` | LR `0.001` | 253.4 | 200.2 | 200.2 ± 33.1 | 76.7% | 3.7% |
| `50000–50099` | LR `0.001` | 251.9 | 201.4 | 201.4 ± 25.5 | 76.7% | 2.7% |
| `50000–50099` | LR `0.001` with touchdown penalty | 243.8 | 217.1 | 217.1 ± 2.7 | 81.3% | 6.0% |
| `60000–60099` | LR `0.001`, `64×64` | 252.5 | 208.6 | 208.6 ± 23.6 | 77.7% | 3.7% |
| `60000–60099` | LR `0.001`, `256×256` | 237.7 | 187.0 | 187.0 ± 13.3 | 68.0% | 3.3% |

**Learning rate.** Raising LR to `0.001` gained **28.4 points in calm** and lost **8.2 points in moderate wind** on average. Its seed 32 checkpoint was the strongest individual mixed-wind result in that comparison, with **256.8 in calm and 236.2 in moderate wind**. The shares scoring at least 200 were **95% and 89%**, respectively. [Mixed learning-rate comparison](results/eval/mixed_lr_holdout_40000/)

**Touchdown penalty.** In seven moderate-wind timeouts from that seed 32 checkpoint, the policy continued to fire a side thruster late in the episode. I tested a training-only cost of `0.10` for firing a side thruster after five consecutive steps with both legs down. The penalty improved the moderate mean by **15.7 points** across training seeds, lowered the calm mean by **8.1**, and raised the moderate timeout count from **8 to 18 out of 300 episodes**. I carried the original reward into the network-width test. [Touchdown wrapper](src/lunar_rl/envs.py) · [Penalty comparison](results/eval/mixed_touchdown_holdout_50000/)

**Network width.** I increased the hidden sizes in both the actor and critic from `64×64` to `256×256` at LR `0.001`. The wider network lost **21.6 points** on the average lower mean. The paired changes on seeds 0, 16, and 32 were **−17.4**, **−13.7**, and **−33.7**. The narrower seed 32 checkpoint scored **253.0 in calm and 234.2 in moderate wind** on this block. [Network-width comparison](results/eval/mixed_width_holdout_60000/)

## Nine mixed-wind experiments

I kept the original reward throughout these experiments. Experiments 1–7 used separate actor and critic networks with two 64-unit hidden layers each. Experiments 8 and 9 used a shared LSTM with separate heads. Each row summarizes three checkpoints, with 100 episodes per checkpoint in each wind. The links show individual means, percentages and timeout counts.

| First episode seed | Training setup | Calm mean | Calm ≥200 | Moderate mean | Moderate ≥200 | Timeouts, calm / moderate |
|---:|:---|---:|---:|---:|---:|---:|
| [70000](results/eval/mixed_pso_holdout_70000/summary.csv) | Fixed LR `0.001` | 247.1 | 92.3% | 178.8 | 67.3% | 14 / 12 |
| 70000 | PSO settings | 244.3 | 92.3% | 208.6 | 77.7% | 7 / 6 |
| [90000](results/eval/mixed_stack4_holdout_90000/summary.csv) | Single observation | 248.8 | 94.7% | 215.9 | 80.0% | 4 / 12 |
| 90000 | Four observations | 235.6 | 94.0% | 206.0 | 76.0% | 2 / 8 |
| [100000](results/eval/mixed_2m_holdout_100000/summary.csv) | 62 updates | 251.7 | 96.0% | 207.5 | 78.3% | 7 / 4 |
| 100000 | 124 updates | 252.1 | 97.0% | 213.3 | 79.0% | 7 / 12 |
| [110000](results/eval/mixed_curriculum_holdout_110000/summary.csv) | 124 updates, standard mix | 251.6 | 96.3% | 212.8 | 81.7% | 6 / 17 |
| 110000 | 124 updates, curriculum | 264.4 | 100.0% | 213.2 | 80.0% | 0 / 11 |
| [120000](results/eval/mixed_lr_decay_holdout_120000/summary.csv) | Fixed learning rate | 263.3 | 99.7% | 216.9 | 81.3% | 0 / 11 |
| 120000 | Linear decay | 266.3 | 100.0% | 216.9 | 82.0% | 0 / 10 |
| [130000](results/eval/mixed_curriculum_70_holdout_130000/summary.csv) | 50% final wind | 264.7 | 99.3% | 221.9 | 83.3% | 2 / 13 |
| 130000 | **70% final wind** | 258.2 | 99.0% | 229.0 | 86.3% | 1 / 15 |
| [140000](results/eval/mixed_transition_history_holdout_140000/summary.csv) | Current observation | 255.6 | 98.3% | 226.5 | 86.0% | 1 / 12 |
| 140000 | Observation and action history | 251.7 | 95.0% | 223.7 | 82.3% | 14 / 17 |
| [150000](results/eval/mixed_lstm_holdout_150000/summary.csv) | Feedforward PPO | 257.2 | 99.0% | 229.7 | 85.3% | 0 / 12 |
| 150000 | Recurrent PPO | 190.1 | 70.7% | 122.7 | 49.3% | 2 / 3 |
| [160000](results/eval/mixed_lstm_lr_holdout_160000/summary.csv) | Recurrent PPO, tuned LR | 194.8 | 71.7% | 127.6 | 48.0% | 5 / 8 |
| 160000 | Recurrent PPO, LR `0.0003` | −132.2 | 0.3% | −163.5 | 0.0% | 0 / 0 |

For each training seed, I subtracted the baseline's lower mean from the variant's lower mean before rounding. Positive values favor the variant.

| Change | Seed 0 | Seed 16 | Seed 32 | Mean change |
|:---|---:|---:|---:|---:|
| [Fixed settings → PSO settings](results/eval/mixed_pso_holdout_70000/paired.csv) | +43.11 | +56.60 | −10.51 | **+29.73** |
| [One observation → four](results/eval/mixed_stack4_holdout_90000/paired.csv) | −4.34 | −12.27 | −13.13 | **−9.91** |
| [62 → 124 updates](results/eval/mixed_2m_holdout_100000/paired.csv) | +11.69 | +5.56 | 0.00 | **+5.75** |
| [Standard mix → curriculum](results/eval/mixed_curriculum_holdout_110000/paired.csv) | +4.13 | +10.69 | −13.75 | **+0.35** |
| [Fixed learning rate → linear decay](results/eval/mixed_lr_decay_holdout_120000/paired.csv) | −30.93 | −11.37 | +42.40 | **+0.03** |
| [50% → 70% final wind](results/eval/mixed_curriculum_70_holdout_130000/paired.csv) | +3.34 | −11.01 | +29.03 | **+7.12** |
| [Current observation → transition history](results/eval/mixed_transition_history_holdout_140000/paired.csv) | −4.40 | +15.28 | −19.42 | **−2.85** |
| [Feedforward → recurrent PPO](results/eval/mixed_lstm_holdout_150000/paired.csv) | −259.33 | −44.19 | −17.48 | **−107.00** |
| [Recurrent PPO → lower learning rate](results/eval/mixed_lstm_lr_holdout_160000/paired.csv) | −153.55 | −348.10 | −371.54 | **−291.06** |

### Mixed-wind PSO

I searched learning rate on a logarithmic scale from `0.0003` to `0.002` and entropy coefficient from `0` to `0.02`. Four particles over two rounds produced seven distinct pairs and one cache hit. I trained each pair for 524,288 steps on each of seeds `48` and `64`, totaling 7,340,032 screening steps. The score was the average of the two seeds' best lower validation means.

The starting pair (`0.001`, `0.01`) scored **179.2**. The winner scored **223.2** with learning rate `0.0009535342572677195` and entropy coefficient `0.007982093095779418`. I retrained that pair for 62 updates on each of the three full-run seeds. The gain came from seeds 0 and 16. These settings became the baseline for later experiments. Experiments 5 and 9 explicitly changed the learning rate. Judging PSO as a search method would require a comparison with another search using the same budget. [Screening scores](results/pso/mixed_01/scores.csv) · [Winning config](results/pso/mixed_01/winner.yaml) · [Confirmation curves](results/curves/confirm_pso_mixed/)

### Four-observation stacking

Wind and turbulence are hidden from the policy. I tested whether a short history would help it infer their effects. I flattened four consecutive eight-value observations into 32 inputs and filled the history with the initial observation at each reset. This also increased the number of first-layer weights. The lower mean fell on all three seeds. Among moderate-wind episodes scoring at least 200, average length rose from 354 to 450 steps. I returned to eight inputs. [Stacking wrapper](src/lunar_rl/envs.py) · [Training curves](results/curves/test_ppo_mixed_stack4/)

### Doubling the training budget

I retrained from scratch for 124 updates per seed. The first 62 updates reproduced the earlier validation scores for every seed. Seeds 0 and 16 improved their best checkpoints after the original cutoff, at steps 1,245,184 and 1,081,344. Seed 32 kept the same weights from step 786,432 and reproduced all 200 test outcomes. I retained the longer budget for its **+5.75** average gain, although moderate-wind timeouts rose from 4 to 12 out of 300. [Extended training curves](results/curves/test_ppo_mixed_2m/)

## Curriculum learning

I tested whether learning to land in calm conditions first would help the policy handle wind. Training began in calm air. Later stages kept a 50% chance of calm at each reset and increased the strength of the windy episodes. Each environment adopted a new stage on its next reset. Validation used calm and full moderate wind throughout. [Schedule](src/lunar_rl/train_ppo.py) · [Training config](results/curves/test_ppo_mixed_curriculum/config.yaml)

| Stage starts at step | PPO updates in stage | Wind probability | Wind power | Turbulence |
|---:|---:|---:|---:|---:|
| 0 | 24 | 0% | 0 | 0 |
| 393,216 | 24 | 50% | 5 | 0.5 |
| 786,432 | 24 | 50% | 7.5 | 0.75 |
| 1,179,648 | 52 | 50% | 10 | 1.0 |

| Training seed | Selected step | Validation calm / moderate | Test calm / moderate | Test ≥200, calm / moderate | Test timeouts, calm / moderate |
|---:|---:|---:|---:|---:|---:|
| [0](results/curves/test_ppo_mixed_curriculum/seed_0.csv) | 1,605,632 | 276.8 / 266.6 | 274.6 / 222.1 | 100% / 81% | 0 / 3 |
| [16](results/curves/test_ppo_mixed_curriculum/seed_16.csv) | 1,966,080 | 271.2 / 233.6 | 270.7 / 224.0 | 100% / 84% | 0 / 6 |
| [32](results/curves/test_ppo_mixed_curriculum/seed_32.csv) | 720,896 | 247.4 / 238.4 | 248.0 / 193.5 | 100% / 75% | 0 / 2 |

Seed 0 scored at least 200 on all ten validation episodes in each wind, but its moderate mean fell **44.5 points** on the 100 held-out episodes. Repeatedly selecting checkpoints on ten fixed episodes per wind can give an optimistic estimate. Seed 16 had the highest lower test mean on this block, while seed 0 led on validation.

On the 206 matched moderate-wind episodes where both configurations scored at least 200, curriculum training raised the mean from 247.3 to 254.8 and reduced average length from 361 to 344 steps. Across all 300 moderate episodes, the number scoring at least 200 fell from 245 to 240. I kept the curriculum as the baseline for the next experiment because it improved calm performance and reduced timeouts in both winds. The **+0.35** average lower-mean change gives little evidence of a consistent improvement in moderate wind. [Episode records](results/eval/mixed_curriculum_holdout_110000/)

## What changed after the first curriculum

### 5. Linear learning-rate decay

I reduced the tuned learning rate linearly to `0.0001` over 124 updates. In the last curriculum stage, the lower validation mean fell below 200 at 6 of 78 checks with decay, compared with 34 of 78 at a fixed rate. These checks repeatedly used the same ten episodes per wind. The held-out gain was only **+0.03**. Seed 32 improved, but seeds 0 and 16 lost ground, so I kept the fixed rate. [Training curves](results/curves/test_ppo_mixed_lr_decay/)

### 6. More moderate wind in the final stage

I changed only the probability of wind at each reset in the last 52 updates, from 50% to **70%**. Moderate scores of at least 200 rose from 250 to 259 out of 300. The calm mean fell by 6.4 points, and the 229 matched moderate episodes where both policies scored at least 200 took about 38 more steps on average. I chose this configuration because it improved the weaker wind by 7.12 points on average. The improvement depended heavily on seed 32, so three seeds give limited evidence about how reliably it will transfer to new training runs. [Selected configuration](results/curves/test_ppo_mixed_curriculum_70/config.yaml)

### 7. Previous observation and action

I gave the agent the previous eight-value observation, the last action encoded as four indicators and the current eight-value observation. At reset I repeated the first observation and set all four indicators to zero. This gave the policy 20 inputs to help it distinguish the effect of its own actions from wind. On 211 matched moderate episodes where both policies reached 200, history shortened flight by 27 steps on average. Across all 300 episodes, however, the count reaching 200 fell from 258 to 247. Seed 32 also timed out 14 times in calm. I kept the eight-input baseline. [Wrapper](src/lunar_rl/envs.py) · [Curves](results/curves/test_ppo_mixed_transition_history/)

### 8. Recurrent PPO

I tested whether a learned memory could help with hidden wind. A shared 32-unit LSTM fed separate 64-unit actor and critic heads. The recurrent network had 9,925 trainable parameters, close to the feedforward network's 9,797. I shuffled sequences of 16 steps, four sequences per minibatch. Each sequence started from its recorded hidden and cell states. During collection I carried memory across rollout boundaries, estimated the remaining value at timeouts using the final observation, and cleared memory for each completed environment.

The recurrent policy lost on all three seeds. Even on the 131 matched moderate episodes where both policies reached 200, it averaged 40 extra steps and 13.6 fewer points. This comparison covers the shared LSTM, its optimization settings and the training budget together. [Recurrent network](src/lunar_rl/agents/recurrent_ppo.py) · [Trainer](src/lunar_rl/train_recurrent_ppo.py) · [Curves](results/curves/test_ppo_mixed_lstm/)

### 9. Lower recurrent learning rate

I repeated experiment 8 at `0.0003`. Average approximate KL divergence, a measure of how much the policy changed per update, fell from 0.0115 to 0.0048. The critic's mean explained variance fell from 0.426 to nearly zero. Only **one of 600** held-out episodes reached 200, in calm. There were no timeouts, but moderate flights lasted only 73 steps on average and 297 of 300 returns were negative. Short episodes alone were a poor measure of landing quality. I retained the feedforward policy from experiment 6. [Curves](results/curves/test_ppo_mixed_lstm_lr_3e-4/) · [Episode records](results/eval/mixed_lstm_lr_holdout_160000/)

## Landing recordings

The [GIFs in the README](README.md) show two tests. For the final model I used the checkpoint from training seed 0 and replayed the first six test seeds, 80000 through 80005, in both conditions. I checked the score in each of the [12 recordings](results/eval/mixed_final_80000/report.md) against the original episode results.

For the earlier comparison I used training seed 0 and episode seed 10000 for each of the three models. The [final comparison](#final-confirmation) uses matched episodes for the original mixed model and experiment 6.

## Reproduce the experiments

From the project directory in PowerShell, install the locked dependencies with uv and Python 3.11. The runs above used Python 3.11.7, Gymnasium 1.4.0, and PyTorch 2.14.1 on CPU. The commands below use the saved run configs and write to experiment names prefixed with `repro_`.

To train just the selected configuration after installing the dependencies, run the following command. This trains all three seeds from scratch. The [verification command](#run-the-submitted-model) is enough to evaluate the supplied weights.

```powershell
& '.\.venv\Scripts\python.exe' -m lunar_rl.train --config results/curves/test_ppo_mixed_curriculum_70/config.yaml --workers 3 --set name=repro_selected_ppo
```

To repeat the full comparison, use these commands instead.

```powershell
uv sync --locked --python 3.11

$python = '.\.venv\Scripts\python.exe'
$windRuns = @('full_ppo_calm', 'full_ppo_moderate', 'full_ppo_mixed')
$moderateRuns = @('tune_ppo_moderate_lr_1e-3', 'confirm_pso_moderate')
$mixedRuns = @('tune_ppo_mixed_lr_1e-3', 'test_ppo_mixed_touchdown', 'test_ppo_mixed_256')
$laterRuns = @(
    'confirm_pso_mixed', 'test_ppo_mixed_stack4', 'test_ppo_mixed_2m'
    'test_ppo_mixed_curriculum', 'test_ppo_mixed_lr_decay', 'test_ppo_mixed_curriculum_70'
    'test_ppo_mixed_transition_history', 'test_ppo_mixed_lstm', 'test_ppo_mixed_lstm_lr_3e-4'
)

foreach ($run in ($windRuns + $moderateRuns + $mixedRuns + $laterRuns)) {
    & $python -m lunar_rl.train --config "results/curves/$run/config.yaml" --set "name=repro_$run"
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $run" }
}

# Separate calm-only reference using the upstream config and seed 2.
& $python -m lunar_rl.train --config results/curves/ppo_lr_1e-3/config.yaml --seed 2 --set name=repro_ppo_lr_1e-3
if ($LASTEXITCODE -ne 0) { throw "Reference training failed" }
```

The saved confirmation configs already contain the winning settings. To repeat the moderate-only search, run `& $python -u tune_pso.py --screen`. To repeat the mixed search, use a fresh output directory for each run. The [search script](tune_pso.py) writes the screening scores and a full-budget `winner.yaml`. Use a new run name when training from that file to keep the original checkpoints.

```powershell
& $python -u tune_pso.py --screen --base-config results/curves/tune_ppo_mixed_lr_1e-3/config.yaml --screen-seeds 48 64 --out results/pso/repro_mixed_01
```

In the same PowerShell session, evaluate the new checkpoints in both winds. The evaluator writes one CSV per training seed and wind, plus a summary for each run.

```powershell
$testRuns = @{
    10000 = $windRuns + $moderateRuns + @('ppo_lr_1e-3')
    20000 = @('full_ppo_moderate', 'tune_ppo_moderate_lr_1e-3')
    30000 = $windRuns + $moderateRuns
    40000 = @('full_ppo_mixed', 'tune_ppo_mixed_lr_1e-3')
    50000 = @('tune_ppo_mixed_lr_1e-3', 'test_ppo_mixed_touchdown')
    60000 = @('tune_ppo_mixed_lr_1e-3', 'test_ppo_mixed_256')
}
$evaluate = 'import torch; torch.set_num_threads(1); from lunar_rl.evaluate import main; main()'

foreach ($seedStart in 10000, 20000, 30000, 40000, 50000, 60000) {
    foreach ($run in $testRuns[$seedStart]) {
        $out = "results/eval/repro_$seedStart/$run"
        $evalArgs = @(
            '-c', $evaluate
            '--agent', 'ppo'
            '--model', "models/repro_$run/seed_*/best_model.pt"
            '--episodes', '100'
            '--seed-start', "$seedStart"
            '--out-dir', $out
            '--summary', "$out/summary.csv"
        )
        & $python @evalArgs
        if ($LASTEXITCODE -ne 0) { throw "Calm evaluation failed for $run" }
        & $python @evalArgs --wind --wind-power 10.0 --turbulence-power 1.0
        if ($LASTEXITCODE -ne 0) { throw "Moderate evaluation failed for $run" }
    }
}
```

For all nine mixed-wind comparisons, run this from the same directory after training. It uses the [comparison helper](mixed_report.py) to verify each training schedule, evaluate both winds and save per-episode results. The output includes a summary and the paired changes for each block. The reserved final block is excluded.

```powershell
@'
from pathlib import Path
import torch
from mixed_report import SEEDS, test, validation

torch.set_num_threads(1)
comparisons = [
    (70000, "tune_ppo_mixed_lr_1e-3", "confirm_pso_mixed"),
    (90000, "confirm_pso_mixed", "test_ppo_mixed_stack4"),
    (100000, "confirm_pso_mixed", "test_ppo_mixed_2m"),
    (110000, "test_ppo_mixed_2m", "test_ppo_mixed_curriculum"),
    (120000, "test_ppo_mixed_curriculum", "test_ppo_mixed_lr_decay"),
    (130000, "test_ppo_mixed_curriculum", "test_ppo_mixed_curriculum_70"),
    (140000, "test_ppo_mixed_curriculum_70", "test_ppo_mixed_transition_history"),
    (150000, "test_ppo_mixed_curriculum_70", "test_ppo_mixed_lstm"),
    (160000, "test_ppo_mixed_lstm", "test_ppo_mixed_lstm_lr_3e-4"),
]
for start, base, variant in comparisons:
    runs = [f"repro_{base}", f"repro_{variant}"]
    entries = [validation(run, seed) for run in runs for seed in SEEDS]
    out = Path("results/eval") / f"repro_{start}"
    df = test(out, start, entries)
    paired = df.pivot(index="seed", columns="run", values="lower")
    paired["gain"] = paired[runs[1]] - paired[runs[0]]
    paired.to_csv(out / "paired.csv")
    print(start, paired["gain"].mean())
'@ | & $python -X utf8 -
```

With the original checkpoints in place, I ran `mixed_report.py select curriculum70` once to save the validation winners, then `mixed_report.py final` to evaluate them and record the GIFs. The selection command refuses to overwrite the saved choices. The repository includes all final episode scores. The selected weights are supplied separately, and the original baseline weights are excluded.
