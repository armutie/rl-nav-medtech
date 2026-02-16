import gymnasium as gym
from gymnasium import spaces
import numpy as np
import math
import os
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback

# --- CONFIGURATION ---
NUM_ENVS = 2
TOTAL_TIMESTEPS = 1_000_000
FINAL_SENSOR_RANGE = 5.0 

# --- CURRICULUM CALLBACK ---
class CurriculumCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(CurriculumCallback, self).__init__(verbose)

    def _on_step(self) -> bool:
        # Pass timestep to env to decide the phase
        self.training_env.env_method("update_difficulty", self.num_timesteps)
        return True

# --- ENVIRONMENT ---
class FastTurtleEnv(gym.Env):
    def __init__(self):
        super(FastTurtleEnv, self).__init__()
        
        # Physics
        self.dt = 0.1          
        self.map_max = 11.0    
        self.limit = 0.6      
        
        # Sensors
        self.lidar_rays = 8   
        self.lidar_range = 6.0 
        self.sensor_range = FINAL_SENSOR_RANGE 
        
        # Episode
        self.max_steps = 600   
        self.current_step = 0
        
        # We use a 'max_spawn_dist' variable instead of raw difficulty 0-1
        self.max_spawn_dist = 3.0 
        self.curriculum_phase = 1 # For logging/debug
        
        # State
        self.agent_pos = np.zeros(3)
        self.target_pos = np.zeros(2)
        self.linear_vel = 0.0
        self.angular_vel = 0.0
        self.prev_dist = 0.0 
        self.was_visible_last_step = False

        # Actions & Obs
        self.action_space = spaces.Box(low=np.array([-1.0, -1.0]), 
                                     high=np.array([1.0, 1.0]), 
                                     dtype=np.float32)
        
        # Obs: Lidar(8) + Target(3) + Velocity(2)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.lidar_rays + 5,), dtype=np.float32)

    def update_difficulty(self, timestep):
        # --- STAGGERED DIFFICULTY LOGIC ---
        if timestep < 200_000:
            # PHASE 1: BABY STEPS
            # Target is always visible (max 3m). 
            # Focus: Learn to drive and brake.
            self.max_spawn_dist = 3.0
            self.curriculum_phase = 1
            
        elif timestep < 400_000:
            # PHASE 2: EXTENSION
            # Target spawns up to 6m. 
            # Focus: Agent occasionally spawns blind, but close enough to find it easily.
            self.max_spawn_dist = 6.0
            self.curriculum_phase = 2
            
        elif timestep < 600_000:
            # PHASE 3: EXPLORATION
            # Target spawns up to 9m.
            # Focus: Agent must actively search half the map.
            self.max_spawn_dist = 9.0
            self.curriculum_phase = 3
            
        else:
            # PHASE 4: MASTERY
            # Full map access (up to 12m, corner to corner).
            self.max_spawn_dist = 12.0
            self.curriculum_phase = 4

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        
        # 1. Spawn Agent
        self.agent_pos = np.array([
            rng.uniform(1.5, self.map_max - 1.5),
            rng.uniform(1.5, self.map_max - 1.5),
            rng.uniform(-math.pi, math.pi)
        ])
        
        # 2. Spawn Target (Using Staggered Max Dist)
        # Note: We still spawn "at least" 1.5m away so it's not instantly collected
        while True:
            angle = rng.uniform(-math.pi, math.pi)
            
            # The Curriculum controls 'self.max_spawn_dist'
            dist = rng.uniform(1.5, self.max_spawn_dist)
            
            tx = self.agent_pos[0] + dist * math.cos(angle)
            ty = self.agent_pos[1] + dist * math.sin(angle)
            
            if self.limit < tx < self.map_max - self.limit and self.limit < ty < self.map_max - self.limit:
                self.target_pos = np.array([tx, ty])
                break
        
        self.linear_vel = 0.0
        self.angular_vel = 0.0
        self.current_step = 0 
        self.prev_dist = np.linalg.norm(self.agent_pos[:2] - self.target_pos)
        
        start_dist = self.prev_dist
        self.was_visible_last_step = (start_dist < self.sensor_range)
        
        return self._get_obs(), {}

    def step(self, action):
        self.current_step += 1
        
        # Physics (Normalized Actions)
        cmd_v = (action[0] + 1.0) * 1.0 
        cmd_w = action[1] * 2.5
        
        self.linear_vel = np.clip(cmd_v, 0, 2.0)
        self.angular_vel = np.clip(cmd_w, -2.5, 2.5)

        self.agent_pos[2] += self.angular_vel * self.dt
        self.agent_pos[2] = (self.agent_pos[2] + np.pi) % (2 * np.pi) - np.pi
        self.agent_pos[0] += self.linear_vel * math.cos(self.agent_pos[2]) * self.dt
        self.agent_pos[1] += self.linear_vel * math.sin(self.agent_pos[2]) * self.dt

        curr_dist = np.linalg.norm(self.agent_pos[:2] - self.target_pos)
        is_visible = curr_dist < self.sensor_range
        
        reward = 0.0
        terminated = False
        truncated = False
        success = False

        # --- 1. VISUAL LOCK REWARDS (No God Mode) ---
        if is_visible:
            # Distance Potential
            diff = self.prev_dist - curr_dist
            if diff > 0:
                reward += diff * 15.0 
            else:
                reward += diff * 20.0 # Heavier penalty for retreating
            
            # Heading Maintenance
            target_angle = math.atan2(self.target_pos[1] - self.agent_pos[1], 
                                      self.target_pos[0] - self.agent_pos[0])
            angle_diff = (target_angle - self.agent_pos[2] + np.pi) % (2 * np.pi) - np.pi
            reward += math.cos(angle_diff) * 0.05
            
            self.was_visible_last_step = True
        else:
            # Blind Penalty
            if self.was_visible_last_step:
                reward -= 2.0 # Lost Contact Penalty
                self.was_visible_last_step = False
            
            reward -= 0.01 # Search urgency

        # --- 2. OUT OF BOUNDS ---
        if self._is_out_of_bounds():
            reward -= 20.0
            terminated = True

        # --- 2. WALL LOGIC (Brake Training) ---
        lidar = self._get_lidar()
        min_lidar = np.min(lidar)
        
        if not terminated:
            if min_lidar < 0.15: 
                reward -= 20.0
                terminated = True
            elif min_lidar < 1.0: 
                # Intelligent braking penalty
                penalty = (1.0 - min_lidar) * self.linear_vel * 0.5
                reward -= penalty

        # --- 3. SUCCESS ---
        if not terminated and curr_dist < 0.6: 
            reward += 20.0
            terminated = True 
            success = True

        self.prev_dist = curr_dist
        if self.current_step >= self.max_steps: 
            truncated = True

        return self._get_obs(), reward, terminated, truncated, {"is_success": success}

    def _is_out_of_bounds(self):
        x, y = self.agent_pos[0], self.agent_pos[1]
        return x < self.limit or x > self.map_max - self.limit or y < self.limit or y > self.map_max - self.limit

    def _get_lidar(self):
        x, y, theta = self.agent_pos
        ranges = np.zeros(self.lidar_rays, dtype=np.float32)
        ray_angles = np.linspace(0, 2*np.pi, self.lidar_rays, endpoint=False) + theta
        
        for i, angle in enumerate(ray_angles):
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            dist = self.lidar_range
            if abs(cos_a) > 1e-6:
                dx = (self.map_max - x) / cos_a if cos_a > 0 else (0.0 - x) / cos_a
                if dx > 0: dist = min(dist, dx)
            if abs(sin_a) > 1e-6:
                dy = (self.map_max - y) / sin_a if sin_a > 0 else (0.0 - y) / sin_a
                if dy > 0: dist = min(dist, dy)
            ranges[i] = dist
        return ranges

    def _get_obs(self):
        lidar = self._get_lidar() / self.lidar_range 
        
        curr_dist = np.linalg.norm(self.agent_pos[:2] - self.target_pos)
        is_visible = 1.0 if curr_dist < self.sensor_range else 0.0
        
        if is_visible:
            target_angle = math.atan2(self.target_pos[1] - self.agent_pos[1], 
                                      self.target_pos[0] - self.agent_pos[0])
            angle_diff = (target_angle - self.agent_pos[2] + np.pi) % (2 * np.pi) - np.pi
            norm_dist = curr_dist / self.map_max
            norm_angle = angle_diff / math.pi
            target_info = np.array([norm_dist, norm_angle, 1.0], dtype=np.float32)
        else:
            target_info = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            
        vel_info = np.array([self.linear_vel / 2.0, self.angular_vel / 2.5], dtype=np.float32)
        return np.concatenate([lidar, target_info, vel_info])

def main():
    log_dir = "./boat_logs_stagger/"
    os.makedirs(log_dir, exist_ok=True)
    
    env = VecMonitor(DummyVecEnv([lambda: FastTurtleEnv() for _ in range(NUM_ENVS)]), log_dir)
    
    curriculum_cb = CurriculumCallback()
    checkpoint_cb = CheckpointCallback(save_freq=50000, save_path='./checkpoints_stagger/', name_prefix='boat_stagger')
    
    print("Training with STAGGERED Curriculum & Visual Lock Rewards...")
    
    model = RecurrentPPO(
        "MlpLstmPolicy", env, verbose=1,
        tensorboard_log=log_dir,
        learning_rate=3e-4,
        batch_size=512,
        n_steps=512,
        ent_coef=0.01
    ) 
    
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=[checkpoint_cb, curriculum_cb])
    model.save("boat_stagger_final")

if __name__ == '__main__':
    main()
