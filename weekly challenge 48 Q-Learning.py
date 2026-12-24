import numpy as np
import matplotlib.pyplot as plt

# Weekly Challenge 48: Reinforcement Learning - Tabular Q-Learning from Scratch
# Author: Ing. Arturo Javier Borbon Rojas

print("🎮 Initializing Q-Learning (Optimal Student Intervention Policy)...")
print("-" * 65)

class StudentRetentionEnv:
    """
    Simulated MDP environment for educational intervention policies.
    Active States: 0 (Safe), 1 (Mild Risk), 2 (High Risk), 3 (Critical Risk)
    Terminal States: 4 (Retained / Graduated), 5 (Dropout)
    Actions: 0 (No Action), 1 (Academic Tutoring), 2 (Intensive Counseling)
    """
    def __init__(self):
        self.n_states = 4
        self.n_actions = 3
        self.state_names = ["Safe", "Mild Risk", "High Risk", "Critical Risk"]
        self.action_names = ["No Action", "Tutoring", "Counseling"]
        self.action_costs = [0.0, -2.0, -5.0]
        self.state = 0

    def reset(self):
        # Start each episode with a random student risk state
        self.state = np.random.randint(0, self.n_states)
        return self.state

    def step(self, action):
        reward = self.action_costs[action]
        r = np.random.rand()

        # Transition dynamics: stronger interventions improve recovery probability
        if self.state == 0:  # Safe
            if r < 0.85:
                return 4, reward + 20.0, True   # Retained
            else:
                self.state = 1
                return self.state, reward, False

        elif self.state == 1:  # Mild Risk
            if action == 0:
                next_s = 0 if r < 0.30 else (2 if r < 0.80 else 1)
            elif action == 1:
                next_s = 0 if r < 0.75 else 1
            else:
                next_s = 0 if r < 0.85 else 1
            self.state = next_s
            return self.state, reward, False

        elif self.state == 2:  # High Risk
            if action == 0:
                if r < 0.55:
                    return 5, reward - 25.0, True  # Dropout
                self.state = 3
            elif action == 1:
                if r < 0.50:
                    self.state = 1
                elif r < 0.85:
                    self.state = 2
                else:
                    return 5, reward - 25.0, True
            else:
                self.state = 1 if r < 0.80 else 2
            return self.state, reward, False

        else:  # Critical Risk (State 3)
            if action == 0:
                return 5, reward - 25.0, True
            elif action == 1:
                if r < 0.45:
                    return 5, reward - 25.0, True
                self.state = 2
            else:
                if r < 0.70:
                    self.state = 2
                elif r < 0.90:
                    self.state = 3
                else:
                    return 5, reward - 25.0, True
            return self.state, reward, False

class QLearningAgent:
    def __init__(self, n_states, n_actions, alpha=0.1, gamma=0.95,
                 epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995):
        self.Q = np.zeros((n_states, n_actions))
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.n_actions = n_actions

    def choose_action(self, state):
        # Epsilon-Greedy Policy: Explore vs. Exploit
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        return np.argmax(self.Q[state])

    def update(self, state, action, reward, next_state, done):
        # Bellman Optimality Equation update
        best_next_q = 0.0 if done else np.max(self.Q[next_state])
        td_target = reward + self.gamma * best_next_q
        td_error = td_target - self.Q[state, action]
        self.Q[state, action] += self.alpha * td_error

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

# --- Training Loop ---
np.random.seed(42)
env = StudentRetentionEnv()
agent = QLearningAgent(env.n_states, env.n_actions)

n_episodes = 1500
episode_rewards = []

print(f"⚙️ Training Q-Learning agent over {n_episodes} simulated student episodes:")

for ep in range(n_episodes):
    state = env.reset()
    total_reward = 0.0
    done = False
    steps = 0

    while not done and steps < 20:
        action = agent.choose_action(state)
        next_state, reward, done = env.step(action)
        agent.update(state, action, reward, next_state, done)
        state = next_state
        total_reward += reward
        steps += 1

    agent.decay_epsilon()
    episode_rewards.append(total_reward)

    if (ep + 1) % 300 == 0 or ep == 0:
        avg_r = np.mean(episode_rewards[-100:])
        print(f"   ➔ Episode {ep+1:04d} | Epsilon: {agent.epsilon:.3f} | Rolling Avg Reward: {avg_r:6.2f}")

print("-" * 65)
print("🏆 LEARNED OPTIMAL INTERVENTION POLICY:")
for s in range(env.n_states):
    best_a = np.argmax(agent.Q[s])
    print(f"   State: {env.state_names[s]:<14} ➔ Optimal Action: {env.action_names[best_a]} (Q = {agent.Q[s, best_a]:.2f})")

# --- Dual-Panel Visualization ---
print("\n🎨 Generating Learning Curve & Q-Table Heatmap...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

# Panel 1: Smoothed Reward Curve (Moving Average)
window = 50
moving_avg = np.convolve(episode_rewards, np.ones(window) / window, mode='valid')
ax1.plot(episode_rewards, alpha=0.2, color='#1f77b4', label="Raw Episode Reward")
ax1.plot(range(window - 1, n_episodes), moving_avg, color='#d62728',
         linewidth=2.2, label=f"{window}-Episode Moving Avg")
ax1.set_title("Q-Learning Convergence (Reward per Episode)", fontsize=12, fontweight='bold')
ax1.set_xlabel("Episode")
ax1.set_ylabel("Cumulative Reward")
ax1.legend(loc='lower right')
ax1.grid(True, linestyle='--', alpha=0.5)

# Panel 2: Learned Q-Table Heatmap
im = ax2.imshow(agent.Q, cmap='YlGnBu', aspect='auto')
ax2.set_xticks(range(env.n_actions))
ax2.set_xticklabels(env.action_names, fontsize=10)
ax2.set_yticks(range(env.n_states))
ax2.set_yticklabels(env.state_names, fontsize=10)
ax2.set_title("Learned Q-Table (State-Action Values)", fontsize=12, fontweight='bold')

# Annotate each cell with its Q-value and star the optimal action
for i in range(env.n_states):
    best_j = np.argmax(agent.Q[i])
    for j in range(env.n_actions):
        val = agent.Q[i, j]
        star = " ★" if j == best_j else ""
        text_color = "white" if val > np.mean(agent.Q) else "black"
        ax2.text(j, i, f"{val:.2f}{star}", ha="center", va="center",
                 color=text_color, fontweight='bold' if j == best_j else 'normal')

fig.colorbar(im, ax=ax2, label="Expected Future Reward (Q-Value)")
plt.tight_layout()
plt.show()