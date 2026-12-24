# Weekly Challenge 48: Reinforcement Learning (Tabular Q-Learning from Scratch)

## Description
For Week 48, I entered the paradigm of **Reinforcement Learning (RL)** by building a **Tabular Q-Learning** agent entirely from scratch using pure Python, NumPy, and Matplotlib.

While supervised models predict *who* is at risk of dropping out, RL answers the decision-making question: *what is the optimal intervention strategy?* Modeled as a Markov Decision Process (MDP), the agent learns to balance intervention costs (No Action, Academic Tutoring, Intensive Counseling) against long-term student retention rewards.

## How it works (The Math)
Q-Learning is a model-free, off-policy algorithm that estimates the optimal action-value function $Q(s, a)$ using the **Bellman Optimality Equation**:
$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$

* **$\alpha$ (Learning Rate):** Controls how quickly new temporal-difference (TD) errors overwrite old estimates.
* **$\gamma$ (Discount Factor):** Weights immediate intervention costs against future retention rewards.
* **$\epsilon$-Greedy Exploration:** Gradually decays exploration probability from $1.0$ to $0.05$, shifting from random experimentation to exploiting the optimal policy.

## Technical Highlights
* **Pure NumPy MDP Simulation:** Custom stochastic environment with state-dependent transition dynamics and resource-cost tradeoffs.
* **Dual-Panel Visualization:** Plots both the 50-episode moving average reward curve and an annotated Q-Table heatmap highlighting the optimal action ($\star$) for every student risk state.

## Dependencies
* Python 3.14.3
* NumPy
* Matplotlib
