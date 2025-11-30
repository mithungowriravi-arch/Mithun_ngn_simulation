# RL-Based MAC Protocol Simulation

This project simulates a Medium Access Control (MAC) protocol where one device uses Q-learning reinforcement learning to optimize its transmission strategy, while the other device uses a traditional random access method. The goal is to minimize collisions in a shared communication channel.

## Features

- **Q-Learning Agent**: Implements Q-learning algorithm for adaptive transmission decisions
- **MAC Environment**: Simulates the collision dynamics between two devices
- **Comprehensive Visualizations**:
  - Collision rate comparison over time
  - Q-table heatmap showing learned values
  - Action distribution analysis
  - Reward history tracking
  - Multiple simulation runs with statistical analysis
- **Data Persistence**: Saves plots and simulation data for further analysis

## Requirements

- Python 3.x
- NumPy
- Matplotlib

## Installation

```bash
pip install numpy matplotlib
```

## Usage

Run the simulation:

```bash
python main.py
```

This will:
1. Run a single simulation comparison between random and RL-based MAC
2. Display comprehensive visualizations
3. Run multiple simulations for statistical significance
4. Save all plots and data to the `results/` directory

## Output Files

The simulation generates the following files in the `results/` directory:

- `collision_comparison.png`: Main comparison plot with 4 subplots
- `multiple_runs_analysis.png`: Statistical analysis of multiple simulation runs
- `simulation_data.pkl`: Pickled data containing collision rates, rewards, and actions
- `q_table_final.npy`: Final Q-table values

## How It Works

### Environment
- **States**: 2 states (no previous collision, previous collision occurred)
- **Actions**: 2 actions per device (silent, transmit)
- **Rewards**:
  - +1.0: Successful transmission (device A transmits, B silent)
  - -1.0: Collision (both devices transmit)
  - 0.0: No transmission or only device B transmits

### Q-Learning Agent
- Uses ε-greedy policy for action selection
- Updates Q-values using temporal difference learning
- Learns to avoid collisions by adapting transmission strategy based on collision history

### Simulation
- Device A: Uses Q-learning (RL-based MAC)
- Device B: Uses random transmission (traditional MAC)
- Tracks collision rates, rewards, and action distributions over time

## Results Interpretation

The RL agent typically learns to:
1. Transmit more aggressively when no recent collisions
2. Become more conservative after collisions
3. Achieve lower collision rates compared to random access
4. Show convergence in Q-values over time

## Customization

You can modify simulation parameters in `main.py`:
- Number of simulation steps
- Q-learning hyperparameters (alpha, gamma, epsilon)
- Number of multiple runs for statistics

## License

This project is open-source and available under the MIT License.