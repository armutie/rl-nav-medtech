import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from turtlesim.msg import Pose
from std_srvs.srv import Empty
from std_msgs.msg import Empty as EmptyMsg
import pygame
import math
import numpy as np
import random
from collections import deque
from config_mem import FINAL_SENSOR_RANGE

# --- CONFIG ---
WINDOW_SIZE = 800
MAP_SIZE_METERS = 11.0
PIXELS_PER_METER = WINDOW_SIZE / MAP_SIZE_METERS

SENSOR_RANGE = FINAL_SENSOR_RANGE
LIDAR_RANGE = 6.0
LIMIT = 0.6
GRID_SIZE = 11
CELL_SIZE = MAP_SIZE_METERS / GRID_SIZE
MAX_STEPS_NO_SUCCESS = 600

# --- REWARD CONFIG ---
R_STEP = -0.1          
R_CRASH = -100.0
R_SUCCESS = 200.0
R_APPROACH_MULT = 50.0 
R_VISIBLE_TICK = 0.01  
R_NEW_CELL = 2.0
R_LIDAR_PENALTY = -0.5

class BoatSim(Node):
    def __init__(self):
        super().__init__('boat_sim_node')
        pygame.init()
        pygame.font.init()
        self.font = pygame.font.SysFont('Consolas', 18)
        self.screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
        pygame.display.set_caption("Search & Rescue Sim (Blind Manual Mode)")

        # State
        self.boat_pose = {'x': 5.5, 'y': 5.5, 'theta': 0.0}
        self.boat_vel = {'v': 0.0, 'w': 0.0}
        self.target_pos = {'x': 8.0, 'y': 7.0}
        self.visited_grid = np.zeros((GRID_SIZE, GRID_SIZE))
        
        # Manual Mode Flag
        self.manual_mode = False
        
        # Metrics
        self.current_step = 0
        self.episode_reward = 0.0
        self.last_episode_reward = 0.0
        self.closest_dist = 0.0
        
        # Viz History
        self.path_history = deque(maxlen=600)

        # ROS
        self.create_subscription(Twist, '/cmd_vel', self.cmd_vel_callback, 10)
        self.pose_pub = self.create_publisher(Pose, '/agent_pose', 10)
        self.target_pub = self.create_publisher(Pose, '/target_pose', 10)
        self.create_service(Empty, '/reset_episode', self.reset_callback)
        self.reset_pub = self.create_publisher(EmptyMsg, '/reset_episode_event', 10)

        # Initialize
        self.reset_positions(full_reset=True)

        self.get_logger().info("CONTROLS: 'M' to Toggle Manual, Arrows to Drive, 'R' to Reset")
        self.create_timer(0.1, self.update)

    def reset_positions(self, full_reset=False):
        if full_reset:
            self.boat_pose['x'] = random.uniform(1.1, 9.9)
            self.boat_pose['y'] = random.uniform(1.1, 9.9)
            self.boat_pose['theta'] = random.uniform(-math.pi, math.pi)
            self.path_history.clear()
            self.visited_grid[:] = 0
            
            self.last_episode_reward = self.episode_reward
            self.episode_reward = 0.0
            self.current_step = 0
            self.get_logger().info("FULL RESET")

        while True:
            self.target_pos['x'] = random.uniform(1.5, 10.0)
            self.target_pos['y'] = random.uniform(1.5, 10.0)
            dist = math.hypot(self.boat_pose['x'] - self.target_pos['x'],
                              self.boat_pose['y'] - self.target_pos['y'])
            if dist > 2.0: break
        
        self.closest_dist = math.hypot(self.boat_pose['x'] - self.target_pos['x'],
                                       self.boat_pose['y'] - self.target_pos['y'])

        if not full_reset:
            self.last_episode_reward = self.episode_reward
            self.episode_reward = 0.0
            self.current_step = 0
            self.visited_grid[:] = 0
            self._mark_visited()
        self.reset_pub.publish(EmptyMsg())

    def reset_callback(self, request, response):
        self.reset_positions(full_reset=True)
        return response

    def cmd_vel_callback(self, msg):
        if not self.manual_mode:
            self.boat_vel['v'] = msg.linear.x
            self.boat_vel['w'] = msg.angular.z

    def handle_input(self):
        keys = pygame.key.get_pressed()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                rclpy.shutdown()
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_m:
                    self.manual_mode = not self.manual_mode
                    self.boat_vel = {'v': 0.0, 'w': 0.0}
                    mode_str = "MANUAL" if self.manual_mode else "AUTO (ROS)"
                    self.get_logger().info(f"Switched to {mode_str} Mode")
                elif event.key == pygame.K_r:
                    self.reset_positions(full_reset=True)

        if self.manual_mode:
            if keys[pygame.K_UP]: self.boat_vel['v'] = 2.0
            elif keys[pygame.K_DOWN]: self.boat_vel['v'] = 0.0
            else: self.boat_vel['v'] = 0.0
            
            if keys[pygame.K_LEFT]: self.boat_vel['w'] = 2.0
            elif keys[pygame.K_RIGHT]: self.boat_vel['w'] = -2.0
            else: self.boat_vel['w'] = 0.0
            
            if keys[pygame.K_SPACE]:
                self.boat_vel['v'] = 0.0
                self.boat_vel['w'] = 0.0
        
        return True

    def _mark_visited(self):
        col = int(self.boat_pose['x'] / CELL_SIZE)
        row = int(self.boat_pose['y'] / CELL_SIZE)
        col = max(0, min(col, GRID_SIZE - 1))
        row = max(0, min(row, GRID_SIZE - 1))
        if self.visited_grid[row, col] == 0:
            self.visited_grid[row, col] = 1
            return True 
        return False

    def get_lidar_min(self):
        x, y = self.boat_pose['x'], self.boat_pose['y']
        return min(x, MAP_SIZE_METERS - x, y, MAP_SIZE_METERS - y)

    def calculate_reward(self, curr_dist, is_visible, success, crash):
        if crash: return R_CRASH
        if success: return R_SUCCESS
        
        total_r = R_STEP
        
        if is_visible:
            diff = self.closest_dist - curr_dist
            if diff > 0:
                total_r += diff * R_APPROACH_MULT
                self.closest_dist = curr_dist
            total_r += R_VISIBLE_TICK
        
        if self._mark_visited():
            total_r += R_NEW_CELL

        if self.get_lidar_min() < 0.6:
            total_r += R_LIDAR_PENALTY

        return total_r

    def update(self):
        if not self.handle_input():
            return

        dt = 0.1

        # Physics
        self.boat_pose['theta'] += self.boat_vel['w'] * dt
        self.boat_pose['theta'] = (self.boat_pose['theta'] + math.pi) % (2 * math.pi) - math.pi
        new_x = self.boat_pose['x'] + self.boat_vel['v'] * math.cos(self.boat_pose['theta']) * dt
        new_y = self.boat_pose['y'] + self.boat_vel['v'] * math.sin(self.boat_pose['theta']) * dt

        # Crash
        crash = False
        if new_x < LIMIT or new_x > MAP_SIZE_METERS - LIMIT or \
           new_y < LIMIT or new_y > MAP_SIZE_METERS - LIMIT:
            crash = True
            new_x = np.clip(new_x, LIMIT, MAP_SIZE_METERS - LIMIT)
            new_y = np.clip(new_y, LIMIT, MAP_SIZE_METERS - LIMIT)

        self.boat_pose['x'] = new_x
        self.boat_pose['y'] = new_y
        self.path_history.append((self.boat_pose['x'], self.boat_pose['y']))
        self.current_step += 1

        # Logic
        curr_dist = math.hypot(self.boat_pose['x'] - self.target_pos['x'],
                               self.boat_pose['y'] - self.target_pos['y'])
        is_visible = curr_dist < SENSOR_RANGE
        success = curr_dist < 0.6

        # Reward
        r = self.calculate_reward(curr_dist, is_visible, success, crash)
        self.episode_reward += r

        # Publish
        agent_msg = Pose()
        agent_msg.x, agent_msg.y, agent_msg.theta = self.boat_pose['x'], self.boat_pose['y'], self.boat_pose['theta']
        self.pose_pub.publish(agent_msg)
        target_msg = Pose()
        target_msg.x, target_msg.y = self.target_pos['x'], self.target_pos['y']
        self.target_pub.publish(target_msg)

        if crash:
            self.get_logger().warn(f"CRASH! Score: {self.episode_reward:.1f}")
            self.reset_positions(full_reset=True)
        elif success:
            self.get_logger().info(f"SUCCESS! Score: {self.episode_reward:.1f}")
            self.reset_positions(full_reset=False)
        elif self.current_step >= MAX_STEPS_NO_SUCCESS:
            self.get_logger().info(f"TIMEOUT ({MAX_STEPS_NO_SUCCESS} steps). Score: {self.episode_reward:.1f}")
            self.reset_positions(full_reset=True)

        self.draw_frame()
        pygame.display.flip()

    def draw_frame(self):
        self.screen.fill((30, 30, 30))
        def w2s(x, y): return int(x * PIXELS_PER_METER), int(WINDOW_SIZE - y * PIXELS_PER_METER)

        bx, by = w2s(self.boat_pose['x'], self.boat_pose['y'])
        tx, ty = w2s(self.target_pos['x'], self.target_pos['y'])

        # Trail
        if len(self.path_history) > 1:
            points = [w2s(p[0], p[1]) for p in self.path_history]
            pygame.draw.lines(self.screen, (200, 200, 200), False, points, 2)

        # Lidar (Visual)
        # for i in range(8):
        #     angle = self.boat_pose['theta'] + (i * (2*math.pi/8))
        #     dist = LIDAR_RANGE
        #     cos_a, sin_a = math.cos(angle), math.sin(angle)
        #     if abs(cos_a) > 1e-6:
        #         dx = (MAP_SIZE_METERS - self.boat_pose['x']) / cos_a if cos_a > 0 else (0 - self.boat_pose['x']) / cos_a
        #         if dx > 0: dist = min(dist, dx)
        #     if abs(sin_a) > 1e-6:
        #         dy = (MAP_SIZE_METERS - self.boat_pose['y']) / sin_a if sin_a > 0 else (0 - self.boat_pose['y']) / sin_a
        #         if dy > 0: dist = min(dist, dy)
        #     end_x = self.boat_pose['x'] + dist * math.cos(angle)
        #     end_y = self.boat_pose['y'] + dist * math.sin(angle)
        #     ex, ey = w2s(end_x, end_y)
        #     color = (255, 50, 50) if dist < 1.0 else (150, 150, 0)
        #     pygame.draw.line(self.screen, color, (bx, by), (ex, ey), 1)

        # Sensor Range Circle (Always Visible)
        pygame.draw.circle(self.screen, (50, 80, 50), (bx, by), int(SENSOR_RANGE * PIXELS_PER_METER), 1)
        
        # --- TARGET LOGIC: BLIND IF OUT OF RANGE ---
        dist_to_target = math.hypot(self.boat_pose['x'] - self.target_pos['x'], self.boat_pose['y'] - self.target_pos['y'])
        is_visible = dist_to_target < SENSOR_RANGE

        if is_visible:
            # Draw Target Red
            pygame.draw.circle(self.screen, (255, 50, 50), (tx, ty), 10)
            pygame.draw.circle(self.screen, (255, 255, 255), (tx, ty), 12, 2)
        else:
            # Draw NOTHING (Blind)
            pass

        # Boat
        end_x = bx + 20 * math.cos(self.boat_pose['theta'])
        end_y = by - 20 * math.sin(self.boat_pose['theta'])
        pygame.draw.circle(self.screen, (0, 200, 255), (bx, by), 15)
        pygame.draw.line(self.screen, (255, 255, 255), (bx, by), (end_x, end_y), 3)

        # HUD (avoid covering the target)
        hud_w, hud_h = 240, 160
        padding = 10
        hud_positions = [
            pygame.Rect(padding, padding, hud_w, hud_h),  # top-left
            pygame.Rect(WINDOW_SIZE - hud_w - padding, padding, hud_w, hud_h),  # top-right
            pygame.Rect(padding, WINDOW_SIZE - hud_h - padding, hud_w, hud_h),  # bottom-left
            pygame.Rect(WINDOW_SIZE - hud_w - padding, WINDOW_SIZE - hud_h - padding, hud_w, hud_h),  # bottom-right
        ]
        target_rect = pygame.Rect(tx - 12, ty - 12, 24, 24)
        panel_rect = next((r for r in hud_positions if not r.colliderect(target_rect)), hud_positions[0])
        pygame.draw.rect(self.screen, (0, 0, 0, 200), panel_rect) 
        pygame.draw.rect(self.screen, (255, 255, 255), panel_rect, 2) 

        score_color = (100, 255, 100) if self.episode_reward >= 0 else (255, 100, 100)
        mode_text = "MANUAL" if self.manual_mode else "AUTO"
        mode_color = (255, 200, 0) if self.manual_mode else (0, 200, 255)
        
        vis_text = "LOCKED" if is_visible else "SEARCHING"
        vis_color = (255, 50, 50) if is_visible else (100, 100, 100)

        text_x = panel_rect.x + 10
        text_y = panel_rect.y + 10
        line_h = 25
        self.screen.blit(self.font.render(f"Live Score: {self.episode_reward:.1f}", True, score_color), (text_x, text_y))
        self.screen.blit(self.font.render(f"Last Run:   {self.last_episode_reward:.1f}", True, (200, 200, 200)), (text_x, text_y + line_h))
        self.screen.blit(self.font.render(f"Mode:       {mode_text}", True, mode_color), (text_x, text_y + line_h * 2))
        self.screen.blit(self.font.render(f"Dist:       {dist_to_target:.2f}m", True, (200, 200, 200)), (text_x, text_y + line_h * 3))
        self.screen.blit(self.font.render(f"Rec. Best:  {self.closest_dist:.2f}m", True, (255, 255, 150)), (text_x, text_y + line_h * 4))
        self.screen.blit(self.font.render(f"Target:     {vis_text}", True, vis_color), (text_x, text_y + line_h * 5))

def main():
    rclpy.init()
    node = BoatSim()
    rclpy.spin(node)
    pygame.quit()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
