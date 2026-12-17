## Recurrent PPO learning-rate experiment

| Run | Seed | Calm mean | ≥200 | Timeouts | Moderate mean | ≥200 | Timeouts | Lower mean | Target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| test_ppo_mixed_lstm | 0 | 91.4 | 21% | 3 | 1.3 | 19% | 6 | 1.3 | No |
| test_ppo_mixed_lstm | 16 | 243.0 | 97% | 0 | 181.3 | 56% | 2 | 181.3 | No |
| test_ppo_mixed_lstm | 32 | 250.1 | 97% | 2 | 200.2 | 69% | 0 | 200.2 | No |
| test_ppo_mixed_lstm_lr_3e-4 | 0 | -120.9 | 0% | 0 | -152.3 | 0% | 0 | -152.3 | No |
| test_ppo_mixed_lstm_lr_3e-4 | 16 | -145.4 | 0% | 0 | -166.8 | 0% | 0 | -166.8 | No |
| test_ppo_mixed_lstm_lr_3e-4 | 32 | -130.4 | 1% | 0 | -171.4 | 0% | 0 | -171.4 | No |

LR 0.000953534 lower mean 127.59

LR 0.0003 lower mean -163.47

Average paired gain -291.06
