import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import os
import pickle

# ----------------------------
# Q-Learning Agent
# ----------------------------

class QLearningAgent:
    def __init__(self, n_states, n_actions, alpha=0.1, gamma=0.9, epsilon=0.1):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha      # learning rate
        self.gamma = gamma      # discount factor
        self.epsilon = epsilon  # exploration rate
        # Q-table: rows = states, columns = actions
        self.Q = np.zeros((n_states, n_actions))

    def select_action(self, state):
        """Choose action using epsilon-greedy policy."""
        if np.random.rand() < self.epsilon:
            # explore
            return np.random.randint(self.n_actions)
        # exploit
        return np.argmax(self.Q[state])

    def update(self, state, action, reward, next_state):
        """Q-learning update rule."""
        best_next = np.max(self.Q[next_state])
        td_target = reward + self.gamma * best_next
        td_error = td_target - self.Q[state, action]
        self.Q[state, action] += self.alpha * td_error

# ----------------------------
# MAC Environment
# ----------------------------

class MACEnvironment:
   def __init__(self):
       self.state = 0  # 0: no collision, 1: collision

   def reset(self):
       self.state = 0

   def step(self, action_A, action_B):
       """action: 0 = silent, 1 = transmit"""
       tx_A = (action_A == 1)
       tx_B = (action_B == 1)

       if tx_A and tx_B:
           reward = -1.0
           next_state = 1
           collision = True
       elif tx_A and not tx_B:
           reward = 1.0
           next_state = 0
           collision = False
       else:
           reward = 0.0
           next_state = 0
           collision = False

       self.state = next_state
       return reward, next_state, collision

   def get_random_action_B(self):
       return 1 if np.random.rand() < 0.5 else 0

# ----------------------------
# Environment constants
# ----------------------------

# State 0: previous slot was OK (no collision)
# State 1: previous slot was collision
N_STATES = 2
# Actions for device A: 0 = stay silent, 1 = transmit
N_ACTIONS = 2

# ----------------------------
# Simulation Classes
# ----------------------------

class Simulation:
    def __init__(self, steps, agent_type='random'):
        self.steps = steps
        self.agent_type = agent_type
        self.env = MACEnvironment()
        self.agent = QLearningAgent(N_STATES, N_ACTIONS) if agent_type == 'rl' else None
        self.collision_rate = []
        self.rewards = []
        self.actions = []
        self.total_collisions = 0

    def run(self):
        self.env.reset()
        state = 0
        for t in range(self.steps):
            if self.agent_type == 'rl':
                action_A = self.agent.select_action(state)
            else:
                action_A = self.env.get_random_action_B()  # random for baseline

            action_B = self.env.get_random_action_B()

            reward, next_state, collision = self.env.step(action_A, action_B)

            if self.agent_type == 'rl':
                self.agent.update(state, action_A, reward, next_state)

            if collision:
                self.total_collisions += 1

            self.collision_rate.append(self.total_collisions / (t + 1))
            self.rewards.append(reward)
            self.actions.append(action_A)
            state = next_state

        return self.collision_rate, self.rewards, self.actions, self.agent.Q if self.agent else None

# ----------------------------
# Visualization Functions
# ----------------------------

def plot_collision_comparison(random_sim, rl_sim, save_path=None):
    """Plot collision rates comparison."""
    plt.figure(figsize=(12, 8))

    # Subplot 1: Collision rates
    plt.subplot(2, 2, 1)
    min_len = min(len(random_sim.collision_rate), len(rl_sim.collision_rate))
    x = np.arange(min_len)
    plt.plot(x, random_sim.collision_rate[:min_len], label="Random MAC")
    plt.plot(x, rl_sim.collision_rate[:min_len], label="RL-based MAC")
    plt.xlabel("Time slots")
    plt.ylabel("Collision rate")
    plt.title("Collision Rate Comparison")
    plt.legend()
    plt.grid(True)

    # Subplot 2: Q-table heatmap
    plt.subplot(2, 2, 2)
    if rl_sim.agent:
        plt.imshow(rl_sim.agent.Q, cmap='viridis', aspect='auto')
        plt.colorbar(label='Q-value')
        plt.xticks([0, 1], ['Silent', 'Transmit'])
        plt.yticks([0, 1], ['No Collision', 'Collision'])
        plt.title("Q-Table Heatmap")
        plt.xlabel("Actions")
        plt.ylabel("States")

    # Subplot 3: Action distribution
    plt.subplot(2, 2, 3)
    actions_rl = rl_sim.actions
    plt.hist(actions_rl, bins=[-0.5, 0.5, 1.5], alpha=0.7, label=['Silent', 'Transmit'], rwidth=0.8)
    plt.xticks([0, 1], ['Silent', 'Transmit'])
    plt.title("RL Agent Action Distribution")
    plt.ylabel("Frequency")

    # Subplot 4: Reward history
    plt.subplot(2, 2, 4)
    rewards_rl = rl_sim.rewards
    plt.plot(rewards_rl, alpha=0.7)
    plt.xlabel("Time slots")
    plt.ylabel("Reward")
    plt.title("Reward History (RL Agent)")
    plt.grid(True)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"Plot saved to {save_path}")
    plt.show()

def plot_multiple_runs(runs=5, steps=2000, save_path=None):
    """Run multiple simulations and plot averages."""
    random_rates = []
    rl_rates = []
    rl_q_tables = []

    for _ in range(runs):
        random_sim = Simulation(steps, 'random')
        rl_sim = Simulation(steps, 'rl')
        random_sim.run()
        rl_sim.run()
        random_rates.append(random_sim.collision_rate)
        rl_rates.append(rl_sim.collision_rate)
        if rl_sim.agent:
            rl_q_tables.append(rl_sim.agent.Q.copy())

    # Average collision rates
    avg_random = np.mean(random_rates, axis=0)
    avg_rl = np.mean(rl_rates, axis=0)

    plt.figure(figsize=(10, 6))
    x = np.arange(steps)
    plt.plot(x, avg_random, label="Average Random MAC", linewidth=2)
    plt.plot(x, avg_rl, label="Average RL-based MAC", linewidth=2)
    plt.fill_between(x, np.min(random_rates, axis=0), np.max(random_rates, axis=0), alpha=0.2, label="Random Range")
    plt.fill_between(x, np.min(rl_rates, axis=0), np.max(rl_rates, axis=0), alpha=0.2, label="RL Range")
    plt.xlabel("Time slots")
    plt.ylabel("Collision rate")
    plt.title(f"Average Collision Rates over {runs} Runs")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"Plot saved to {save_path}")
    plt.show()

    return random_rates, rl_rates, rl_q_tables

# ----------------------------
# Main: run simulations and plot
# ----------------------------

if __name__ == "__main__":
    # Set seed for reproducibility
    np.random.seed(42)

    # Create results directory
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)

    print("Running MAC Protocol Simulations...")

    # Run single simulations
    print("Running single simulation comparison...")
    random_sim = Simulation(steps=3000, agent_type='random')
    rl_sim = Simulation(steps=3000, agent_type='rl')

    random_sim.run()
    rl_sim.run()

    # Display and save comprehensive visualizations
    plot_collision_comparison(random_sim, rl_sim, save_path=os.path.join(results_dir, "collision_comparison.png"))

    # Run multiple simulations for statistical significance
    print("Running multiple simulations for averages...")
    random_rates, rl_rates, rl_q_tables = plot_multiple_runs(runs=5, steps=2000, save_path=os.path.join(results_dir, "multiple_runs_analysis.png"))

    # Save simulation data
    print("Saving simulation data...")
    data = {
        'single_run': {
            'random': {
                'collision_rate': random_sim.collision_rate,
                'rewards': random_sim.rewards,
                'actions': random_sim.actions
            },
            'rl': {
                'collision_rate': rl_sim.collision_rate,
                'rewards': rl_sim.rewards,
                'actions': rl_sim.actions,
                'q_table': rl_sim.agent.Q if rl_sim.agent else None
            }
        },
        'multiple_runs': {
            'random_rates': random_rates,
            'rl_rates': rl_rates,
            'rl_q_tables': rl_q_tables
        }
    }

    with open(os.path.join(results_dir, "simulation_data.pkl"), 'wb') as f:
        pickle.dump(data, f)

    # Save final Q-table separately
    if rl_sim.agent:
        np.save(os.path.join(results_dir, "q_table_final.npy"), rl_sim.agent.Q)

    print(f"Simulations complete. Results saved to {results_dir}/ directory.")
    print("Files saved:")
    print("- collision_comparison.png")
    print("- multiple_runs_analysis.png")
    print("- simulation_data.pkl")
    print("- q_table_final.npy")