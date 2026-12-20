
"""
Week 1: REINFORCE on CartPole-v1
WiDS 6.0 - From Zero to Reasoner

Run:
    python reinforce_cartpole.py
    python reinforce_cartpole.py --baseline
    python reinforce_cartpole.py --episodes 500 --seed 1
    python reinforce_cartpole.py --episodes 500 --seed 1 --baseline
"""

import argparse

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


class Policy(nn.Module):
    """Maps a 4-dimensional CartPole state to action probabilities."""

    def __init__(self, obs_dim=4, n_actions=2, hidden=64):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, obs):
        return torch.distributions.Categorical(
            logits=self.net(obs)
        )


class ValueNetwork(nn.Module):
    """Estimates the expected return from a state."""

    def __init__(self, obs_dim=4, hidden=64):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs):
        return self.net(obs).squeeze(-1)


def run_episode(env, policy):
    """Collects log probabilities, rewards and visited states."""

    obs, _ = env.reset()

    log_probs = []
    rewards = []
    states = []

    done = False

    while not done:
        states.append(obs.copy())

        dist = policy(
            torch.as_tensor(obs, dtype=torch.float32)
        )

        action = dist.sample()
        log_probs.append(dist.log_prob(action))

        obs, reward, terminated, truncated, _ = env.step(
            action.item()
        )

        rewards.append(reward)
        done = terminated or truncated

    return (
        torch.stack(log_probs),
        rewards,
        torch.tensor(np.array(states), dtype=torch.float32),
    )


def discounted_returns(rewards, gamma):
    """Calculates discounted returns G_t."""

    returns = []
    g = 0.0

    for reward in reversed(rewards):
        g = reward + gamma * g
        returns.append(g)

    return torch.tensor(
        returns[::-1],
        dtype=torch.float32,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    env = gym.make("CartPole-v1")
    env.reset(seed=args.seed)

    # Policy network and optimizer
    policy = Policy()
    opt = torch.optim.Adam(
        policy.parameters(),
        lr=args.lr,
    )

    # Value network and its separate optimizer
    value_net = ValueNetwork()
    value_opt = torch.optim.Adam(
        value_net.parameters(),
        lr=args.lr,
    )

    lengths = []

    for ep in range(args.episodes):

        # Collect one episode
        log_probs, rewards, states = run_episode(env, policy)

        # Calculate discounted returns
        returns = discounted_returns(rewards, args.gamma)

        if args.baseline:

            # Predict state values
            values = value_net(states)

            # Calculate advantages
            advantages = returns - values.detach()

            # Train value network using MSE loss
            value_loss = nn.functional.mse_loss(
                values,
                returns,
            )

            value_opt.zero_grad()
            value_loss.backward()
            value_opt.step()

        else:

            # Normalize returns for vanilla REINFORCE
            advantages = (
                returns - returns.mean()
            ) / (returns.std() + 1e-8)

        # Policy-gradient update
        loss = -(log_probs * advantages).sum()

        opt.zero_grad()
        loss.backward()
        opt.step()

        lengths.append(len(rewards))

        if (ep + 1) % 50 == 0:
            print(
                f"episode {ep + 1:4d}  "
                f"mean length (last 50): "
                f"{np.mean(lengths[-50:]):6.1f}"
            )

    # Save episode lengths for comparison across seeds
    mode = "baseline" if args.baseline else "vanilla"

    filename = f"{mode}_seed{args.seed}.npy"

    np.save(filename, np.array(lengths))

    print(f"Saved {filename}")

    # Plot individual learning curve
    if plt is not None:

        plt.figure(figsize=(9, 5))

        plt.plot(
            lengths,
            alpha=0.4,
            label="Episode length",
        )

        if len(lengths) >= 20:
            smooth = np.convolve(
                lengths,
                np.ones(20) / 20,
                mode="valid",
            )

            plt.plot(
                range(19, len(lengths)),
                smooth,
                label="20-episode mean",
            )

        plt.xlabel("Episode")
        plt.ylabel("Steps balanced (max 500)")

        plt.legend()

        plt.title(
            "REINFORCE on CartPole-v1"
            + (" + baseline" if args.baseline else "")
        )

        plt.savefig(
            "cartpole_curve.png",
            dpi=120,
            bbox_inches="tight",
        )

        plt.show()

        print("Saved cartpole_curve.png")

    env.close()


if __name__ == "__main__":
    main()
