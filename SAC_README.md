# Discrete Soft Actor-Critic (SAC)

## Setup

pip install -r requirements.txt

wandb login

## Training

Train all environments and hyperparameter combinations:

python -m sac.train --all-envs --sweep --final-eval

Train a single configuration:

python -m sac.train --env CartPole-v1 --gamma 0.9 --lr 1e-3 --final-eval

## Environments

- CartPole-v1
- Acrobot-v1
- MountainCar-v0

## Hyperparameters

- Gamma: 0.5, 0.7, 0.9
- Learning rate: 1e-3, 1e-4, 1e-5
- Hidden layers: 128, 128
- Batch size: 128
- Replay buffer: 100000
- Tau: 0.005
- Initial alpha: 0.2
- Seed: 42

## Evaluation

The best configuration for each environment is selected
using validation rewards and evaluated over 100 episodes.

## Algorithm Comparison

python -m sac.compare --no-video

## Results

- checkpoints/: Trained models
- results/: Training and evaluation results
- videos/: Recorded episodes
- report/: Experimental results
