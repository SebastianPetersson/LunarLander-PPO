## Final confirmation

I selected test_ppo_mixed_curriculum_70 and used the highest lower validation mean to choose one checkpoint per configuration. The selected policy scored 267.372 on validation and the original mixed policy scored 244.980. I fixed both checkpoints before testing on episodes 80000–80099 in each wind.

| Run | Seed | Calm mean | ≥200 | Timeouts | Moderate mean | ≥200 | Timeouts | Lower mean | Target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| full_ppo_mixed | 16 | 242.2 | 96% | 4 | 219.2 | 82% | 6 | 219.2 | No |
| test_ppo_mixed_curriculum_70 | 0 | 270.8 | 99% | 0 | 241.7 | 84% | 8 | 241.7 | No |

The target requires a mean of at least 260 and at least 95 scores of 200 or more in each wind. Each timeout count is out of 100 episodes.

[Locked checkpoints](selection.json) · [Final results](summary.csv)

Each score links to a recording of the same model on one of the first six test seeds.

| Test seed | Calm | Moderate wind |
|---:|---:|---:|
| 80000 | [280.7](../../../assets/wind-study/final_80000_calm.gif) | [143.2](../../../assets/wind-study/final_80000_moderate.gif) |
| 80001 | [304.0](../../../assets/wind-study/final_80001_calm.gif) | [314.9](../../../assets/wind-study/final_80001_moderate.gif) |
| 80002 | [293.7](../../../assets/wind-study/final_80002_calm.gif) | [304.0](../../../assets/wind-study/final_80002_moderate.gif) |
| 80003 | [251.8](../../../assets/wind-study/final_80003_calm.gif) | [114.2](../../../assets/wind-study/final_80003_moderate.gif) |
| 80004 | [292.4](../../../assets/wind-study/final_80004_calm.gif) | [266.9](../../../assets/wind-study/final_80004_moderate.gif) |
| 80005 | [230.0](../../../assets/wind-study/final_80005_calm.gif) | [216.0](../../../assets/wind-study/final_80005_moderate.gif) |
