from stable_baselines3 import PPO   
from environments.chip_env import ChipPlacementEnv

# Create environment
env = ChipPlacementEnv(grid_size=10, num_blocks=5)

model = PPO("MultiInputPolicy", env, verbose=1)
model.learn(total_timesteps=10000)

model.save("chip_placer")