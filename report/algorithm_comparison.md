# Common held-out test comparison

| Algorithm | Environment | Gamma | LR | Mean reward | Mean duration | Duration SD |
|---|---|---:|---:|---:|---:|---:|
| ppo | CartPole-v1 | 0.9 | 0.001 | 500.00 | 500.00 | 0.00 |
| a2c | CartPole-v1 | 0.9 | 0.0001 | 500.00 | 500.00 | 0.00 |
| sac | CartPole-v1 | 0.9 | 0.001 | 500.00 | 500.00 | 0.00 |
| ppo | Acrobot-v1 | 0.7 | 0.001 | -116.58 | 117.55 | 79.66 |
| a2c | Acrobot-v1 | 0.7 | 0.001 | -108.63 | 109.63 | 38.42 |
| sac | Acrobot-v1 | 0.5 | 1e-05 | -483.68 | 483.83 | 45.20 |
| ppo | MountainCar-v0 | 0.5 | 0.001 | -200.00 | 200.00 | 0.00 |
| a2c | MountainCar-v0 | 0.9 | 0.001 | -200.00 | 200.00 | 0.00 |
| sac | MountainCar-v0 | 0.9 | 1e-05 | -178.49 | 178.49 | 23.33 |

All rows use the same held-out seed list. Missing rows were not evaluated.
Training-time comparisons must use actual training summaries and comparable hardware.
