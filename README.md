# Performance Evaluation of Bandit Learning Algorithms - ShanghaiTech SI140A Fall 2024

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Course Project of ShanghaiTech SI140A Probability & Statistics for EECS

## TL;DR

This project evaluates multi-armed bandit algorithms for sequential decision-making under uncertainty. Part 1 implements and compares three classical algorithms—ε-greedy, UCB, and Thompson Sampling (TS)—on a three-arm Bernoulli bandit. Through 200 trials with N=5000 time slots, TS with informative priors achieves the smallest gap (9.38) from the oracle value of 3500, outperforming ε-greedy (best gap: 83.79) and UCB (best gap: 92.11). The study analyzes the exploration-exploitation trade-off and extends to dependent arm scenarios using mutual information and the Chow-Liu algorithm. Part 2 investigates Bayesian bandits, demonstrating that the intuitive policy of selecting arms with highest expected θ is suboptimal compared to TS. Using Value Iteration with state space truncation, we approximate the optimal policy and derive recurrence equations for expected total discounted rewards, achieving convergence after 90 iterations.

## Project Structure

### Part 1: Classical Bandit Algorithms

1. **Algorithm Implementation**
   - ε-greedy Algorithm (ε ∈ {0.1, 0.5, 0.9})
   - UCB (Upper Confidence Bound) Algorithm (c ∈ {1, 5, 10})
   - Thompson Sampling Algorithm (with uniform and informative priors)

2. **Performance Evaluation**
   - Oracle Value Calculation: N × max(θ) = 5000 × 0.7 = 3500
   - 200 independent trials for statistical significance
   - Gap analysis between algorithm performance and oracle value

3. **Key Findings**
   | Algorithm | Best Parameter | Average Reward | Gap |
   |-----------|----------------|----------------|-----|
   | ε-greedy | ε = 0.1 | 3416.21 | 83.79 |
   | UCB | c = 1 | 3407.89 | 92.11 |
   | TS (uniform prior) | α=β=(1,1,1) | 3482.53 | 17.47 |
   | TS (informative prior) | α=(601,401,2), β=(401,601,3) | 3490.62 | **9.38** |

4. **Extended Research**
   - Exploration-Exploitation Trade-off Analysis
   - Dependent Arm Scenarios using Mutual Information and Chow-Liu Algorithm

### Part 2: Bayesian Bandit Algorithms

1. **Intuitive Policy Simulation**
   - Policy: Select arm with highest current expected θ
   - Simulation with 1000 trials over 1000 time steps

2. **Suboptimality Demonstration**
   - Comparison between Intuitive Policy and Thompson Sampling
   - TS achieves higher average reward (10.42 vs 9.78) with lower variance

3. **Theoretical Analysis**
   - Derivation of recurrence equations for expected total discounted reward
   - Value Iteration algorithm for optimal policy approximation

4. **Optimal Policy Extraction**
   - State space truncation (α_max = β_max = 25)
   - Convergence achieved after 90 iterations

## Environment Setup

```bash
# Required packages
pip install numpy matplotlib

# Run the notebook
jupyter notebook bandit_algorithms.ipynb
```

## Key Concepts

### Multi-Armed Bandit Problem
A sequential decision-making problem where an agent must choose among multiple arms (actions) to maximize cumulative reward over time, balancing exploration (trying new arms) and exploitation (using the best-known arm).

### Algorithms Overview

- **ε-greedy**: Explores with probability ε, exploits with probability 1-ε
- **UCB**: Selects arms based on upper confidence bounds, balancing uncertainty
- **Thompson Sampling**: Bayesian approach that samples from posterior distributions

### Exploration-Exploitation Trade-off
The fundamental challenge in bandit problems:
- **Exploitation**: Selecting the currently best-known arm for immediate reward
- **Exploration**: Trying less-certain arms to gather information for future decisions

## Results Visualization

The notebook includes comprehensive visualizations:
- Gap vs Epsilon for ε-greedy Algorithm
- Gap vs Confidence Parameter (c) for UCB Algorithm
- Gap comparison for Thompson Sampling with different priors
- Optimal policy heatmaps
- Value function 3D surface plots

## Authors

- **Yifan Liu**
- **Jiawen Dai**
- **Jiajin Dai**

All team members jointly completed the preliminary preparation, theoretical research, algorithm modification and result review of this project.

## References

1. Chow, C. K., & Liu, C. N. (1968). *Approximating discrete probability distributions with dependence trees*. IEEE Transactions on Information Theory.
2. Agrawal, S., & Goyal, N. (2013). *Thompson sampling for contextual bandits with linear payoffs*. ICML.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
