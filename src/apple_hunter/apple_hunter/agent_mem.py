import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Empty
from turtlesim.msg import Pose
from sb3_contrib import RecurrentPPO
import numpy as np
import math
from config_mem import FINAL_SENSOR_RANGE

class LSTMPolicyNode(Node):
    def __init__(self):
        super().__init__('lstm_policy_node')

        # Load Recurrent Model
        # Ensure you have sb3-contrib installed
        self.model = RecurrentPPO.load("boat_stagger_final.zip", device="cpu")
        
        # LSTM hidden states (Actor, Critic)
        # None implies initial zero state
        self.lstm_states = None 
        # Start flag to reset LSTM on first run
        self.episode_starts = np.ones((1,), dtype=bool)

        # State vars
        self.agent_pose = None
        self.target_pos = None
        self.last_cmd = np.array([0.0, 0.0]) # v, w
        self.map_max = 11.0
        self.lidar_range = 6.0
        self.sensor_range = FINAL_SENSOR_RANGE

        # ROS
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(Pose, '/agent_pose', self.agent_callback, 10)
        self.create_subscription(Pose, '/target_pose', self.target_callback, 10)
        self.create_subscription(Empty, '/reset_episode_event', self.reset_callback, 10)

        # 10 Hz Control Loop
        self.create_timer(0.1, self.control_loop)
        self.get_logger().info("LSTM Policy Node Ready (Continuous Flow)")
        self.get_logger().info("Waiting for episode reset signals on /reset_episode_event")

    def reset_callback(self, msg):
        self.lstm_states = None
        self.episode_starts[0] = True
        self.get_logger().info("Episode reset detected: LSTM state cleared")

    def agent_callback(self, msg):
        self.agent_pose = np.array([msg.x, msg.y, msg.theta], dtype=np.float32)

    def target_callback(self, msg):
        self.target_pos = np.array([msg.x, msg.y], dtype=np.float32)

    def _compute_lidar(self, x, y, theta):
        """Calculates 8 raycasts based on map boundaries."""
        num_rays = 8
        ranges = np.zeros(num_rays, dtype=np.float32)
        ray_angles = np.linspace(0, 2*np.pi, num_rays, endpoint=False) + theta
        
        for i, angle in enumerate(ray_angles):
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)
            dist = self.lidar_range
            
            # X Intersections
            if abs(cos_a) > 1e-6:
                dx = (self.map_max - x) / cos_a if cos_a > 0 else (0.0 - x) / cos_a
                if dx > 0: dist = min(dist, dx)
            # Y Intersections
            if abs(sin_a) > 1e-6:
                dy = (self.map_max - y) / sin_a if sin_a > 0 else (0.0 - y) / sin_a
                if dy > 0: dist = min(dist, dy)
            
            ranges[i] = dist
        return ranges

    def control_loop(self):
        if self.agent_pose is None or self.target_pos is None:
            return

        # 1. Build Observation [Size 13]
        
        # A. Lidar (8), normalized
        lidar = self._compute_lidar(self.agent_pose[0], self.agent_pose[1], self.agent_pose[2]) / self.lidar_range
        
        # B. Target Info (3)
        dist = np.linalg.norm(self.agent_pose[:2] - self.target_pos)
        is_visible = 1.0 if dist < self.sensor_range else 0.0
        
        if is_visible:
            # Calculate relative angle
            global_angle = math.atan2(self.target_pos[1] - self.agent_pose[1], 
                                      self.target_pos[0] - self.agent_pose[0])
            rel_angle = (global_angle - self.agent_pose[2] + np.pi) % (2 * np.pi) - np.pi
            target_info = np.array([dist / self.map_max, rel_angle / math.pi, 1.0], dtype=np.float32)
        else:
            target_info = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            
        # C. Velocity (2)
        vel_info = np.array([self.last_cmd[0] / 2.0, self.last_cmd[1] / 2.5], dtype=np.float32)

        # Combine
        obs = np.concatenate([lidar, target_info, vel_info]).astype(np.float32)
        
        # 2. Predict (LSTM)
        # We must pass the hidden states to maintain memory
        action, self.lstm_states = self.model.predict(
            obs, 
            state=self.lstm_states, 
            episode_start=self.episode_starts,
            deterministic=True
        )
        
        # After first step, we are no longer at start
        self.episode_starts[0] = False

        # 3. Publish
        linear_vel = np.clip((action[0] + 1.0) * 1.0, 0.0, 2.0)
        angular_vel = np.clip(action[1] * 2.5, -2.5, 2.5)
        
        self.last_cmd = np.array([linear_vel, angular_vel])

        twist = Twist()
        twist.linear.x = float(linear_vel)
        twist.angular.z = float(angular_vel)
        self.cmd_pub.publish(twist)

def main(args=None):
    rclpy.init(args=args)
    node = LSTMPolicyNode()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()
