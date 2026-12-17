## Mixed-wind PSO comparison

I screened learning rate and entropy coefficient on seeds 48 and 64 with four particles over two rounds. Each distinct pair received 524,288 steps per seed. I ranked pairs by the average of the two best lower validation means. The winning learning rate was 0.0009535342572677195 and the entropy coefficient was 0.007982093095779418. I retrained this pair for 1,015,808 steps per seed.

Each checkpoint faced episodes 70000–70099 in each wind. Timeouts count truncations out of 100. The target requires a mean of at least 260 and at least 95 scores of 200 or more in each wind for the same checkpoint.

| Run | Seed | Calm mean | ≥200 | Timeouts | Moderate mean | ≥200 | Timeouts | Lower mean | Target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| tune_ppo_mixed_lr_1e-3 | 0 | 252.4 | 93% | 7 | 166.3 | 65% | 3 | 166.3 | No |
| tune_ppo_mixed_lr_1e-3 | 16 | 235.5 | 91% | 1 | 162.8 | 61% | 1 | 162.8 | No |
| tune_ppo_mixed_lr_1e-3 | 32 | 253.4 | 93% | 6 | 207.5 | 76% | 8 | 207.5 | No |
| confirm_pso_mixed | 0 | 244.5 | 90% | 0 | 209.4 | 79% | 0 | 209.4 | No |
| confirm_pso_mixed | 16 | 248.4 | 97% | 0 | 219.4 | 77% | 1 | 219.4 | No |
| confirm_pso_mixed | 32 | 239.8 | 90% | 7 | 197.0 | 77% | 5 | 197.0 | No |

The average lower mean was 178.8 for the fixed settings and 208.6 for the PSO settings. Paired changes for seeds 0, 16 and 32 were +43.1, +56.6, -10.5, averaging **+29.7**. [Paired results](paired.csv)
