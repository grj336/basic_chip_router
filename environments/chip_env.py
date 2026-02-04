import gymnasium as gym
from gymnasium import spaces
import numpy as np
# from pydantic import BaseModel

class ChipPlacementEnv(gym.Env):
    def __init__(
        self, 
        grid_size: int = 10, 
        num_blocks: int = 5,
        max_attempts_per_block: int = 10
    ):
        super().__init__()
        self.grid_size=grid_size
        self.num_blocks=num_blocks
        self.attempts_for_current_block = 0
        self.max_attempts_per_block = max_attempts_per_block

        # Action: Discreet coordination selection (0 to grid_size^2-1)
        self.action_space=spaces.Discrete(grid_size**2)

        # Observation: Grid state + index of plaed block
        self.observation_space=spaces.Dict({
            "grid": spaces.Box(low=0, high=1, shape=(grid_size, grid_size), dtype=np.float32),
            "current_block": spaces.Discrete(num_blocks + 1)
        })

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.grid=np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.placed_coords=[]
        self.current_block_idx = 0

        return self._get_obs(), {}

    def _get_obs(self):
        return {
            "grid": self.grid.copy(),
            "current_block": self.current_block_idx
        }

    def step(self, action):
        # Convert flat actions to 2D coordinates
        x, y = divmod(action, self.grid_size)
        
        # Logic: Check overlaps and peanalise heavily
        reward = 0
        terminated = False

        if self.grid[x, y] == 1:
            reward = -10
            self.attempts_for_current_block += 1
        else:
            # Place the block
            self.grid[x, y] = 1
            self.placed_coords.append((x, y))
            
            # Calc HPWL if more than one block is placed
            if len(self.placed_coords) > 1:
                reward -= self._calculate_hpwl()
        
            self.current_block_idx += 1
            self.attempts_for_current_block = 0

        if self.attempts_for_current_block >= self.max_attempts_per_block:
            # Find first free cell
            free_cells = np.argwhere(self.grid == 0)
            if len(free_cells) > 0:
                fx, fy = free_cells[0]
                self.grid[fx, fy] = 1
                self.placed_coords.append((fx, fy))

            reward -= 20  # extra penalty for being rescued
            self.current_block_idx += 1
            self.attempts_for_current_block = 0

        # Check if all blocks are placed
        if self.current_block_idx >= self.num_blocks:
            terminated = True

        return self._get_obs(), reward, terminated, False, {}

    def _calculate_hpwl(self):
        """Calculate Half-Perimeter Wirelength for all placed blocks"""
        if len(self.placed_coords) < 2:
            return 0
        
        # Get min/max x and y coordinates
        x_coords = [coord[0] for coord in self.placed_coords]
        y_coords = [coord[1] for coord in self.placed_coords]
        
        min_x, max_x = min(x_coords), max(x_coords)
        min_y, max_y = min(y_coords), max(y_coords)
        
        # Calculate HPWL
        hpwl = (max_x - min_x) + (max_y - min_y)
        return hpwl
