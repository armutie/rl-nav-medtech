# Apple Hunter (Memory Agent)

Reinforcement learning project for a search-and-rescue style boat agent.

## What This Repo Does
- Trains a recurrent policy (LSTM) in a custom Gymnasium environment.
- Runs a ROS 2 + Pygame simulator that publishes agent and target state.
- Runs an inference node that loads a trained model and publishes `/cmd_vel`.

## Project Layout
Primary workflow scripts live in `src/apple_hunter/apple_hunter/`:
- `train_mem.py` - training entrypoint
- `sim_mem.py` - simulator node
- `agent_mem.py` - inference/control node

Other key files:
- `src/apple_hunter/apple_hunter/config_mem.py` - shared constants
- `src/apple_hunter/apple_hunter/boat_stagger_final.zip` - default trained model

## Requirements
- Python 3.10+
- ROS 2 (with `rclpy`, `geometry_msgs`, `turtlesim`, `std_srvs`, `std_msgs`)
- Python packages: `numpy`, `pygame`, `gymnasium`, `stable-baselines3`, `sb3-contrib`

## Setup
1. Create and activate a virtual environment.
2. Install Python dependencies:

```bash
pip install numpy pygame gymnasium stable-baselines3 sb3-contrib
```

3. Build the ROS package from repo root:

```bash
colcon build
source install/setup.bash
```

## Quickstart
From repo root, open two terminals.

1. Terminal A: run simulator
```bash
source install/setup.bash
cd src/apple_hunter/apple_hunter
python3 sim_mem.py
```

2. Terminal B: run trained agent
```bash
source install/setup.bash
cd src/apple_hunter/apple_hunter
python3 agent_mem.py
```

Optional: train a new model
```bash
cd src/apple_hunter/apple_hunter
python3 train_mem.py
```

Training checkpoints are saved to `src/apple_hunter/apple_hunter/checkpoints_stagger/`.

## Notes
- `agent_mem.py` loads `boat_stagger_final.zip` by default.
- If your model path/name differs, update the load path in `agent_mem.py`.
