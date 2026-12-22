#pragma once

#include <mujoco/mujoco.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "geometry_msgs/msg/twist.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"
#include "tf2_ros/static_transform_broadcaster.h"
#include "tf2_ros/transform_broadcaster.h"

namespace mujoco_sim {

struct RobotStateSnapshot {
  std::vector<double> qpos;
  std::vector<double> qvel;
  std::vector<double> actuator_force;
  double sim_time = 0.0;
  uint64_t step_count = 0;
};

class MujocoSimNode : public rclcpp::Node {
 public:
  MujocoSimNode();
  ~MujocoSimNode() override;

  MujocoSimNode(const MujocoSimNode&) = delete;
  MujocoSimNode& operator=(const MujocoSimNode&) = delete;

 private:
  void init_mujoco();
  void init_lidar_rays();
  void publish_static_tf();
  void physics_loop();
  void viewer_loop();
  void publish_state();
  void publish_lidar();
  void on_joint_targets(const std_msgs::msg::Float64MultiArray::SharedPtr msg);

  // MuJoCo handles (each thread exclusively owns its own mjData)
  mjModel* m_ = nullptr;
  mjData* d_ = nullptr;
  mjData* d_lidar_ = nullptr;
  mjData* d_vis_ = nullptr;

  int num_actuators_ = 0;
  int lidar_site_id_ = -1;
  int head_cam_id_ = -1;
  int base_body_id_ = 1;

  std::vector<std::string> joint_names_;
  std::vector<int> act_qpos_adr_;
  std::vector<int> act_dof_adr_;
  std::vector<double> q_nom_;

  // Parameters
  std::string xml_path_;
  std::string keyframe_name_;
  double start_x_ = -8.0;
  double start_y_ = 0.0;
  double start_yaw_ = 0.0;
  double real_time_factor_ = 1.0;
  double watchdog_timeout_ms_ = 100.0;
  int lidar_n_elev_ = 24;
  int lidar_n_azim_ = 180;
  double lidar_cutoff_ = 12.0;
  double lidar_rate_hz_ = 15.0;
  bool use_viewer_ = true;
  bool enable_viewer_teleop_ = true;
  bool enable_camera_ = true;
  std::string camera_name_ = "head_cam";
  int camera_width_ = 640;
  int camera_height_ = 480;
  double camera_rate_hz_ = 50.0;

  // Multi-thread synchronization
  std::atomic<bool> running_{false};
  std::atomic<int> pending_trip_{0};
  std::thread physics_thread_;
  std::thread viewer_thread_;

  std::mutex state_mutex_;
  RobotStateSnapshot state_snap_;

  std::mutex cmd_mutex_;
  std::vector<double> target_q_;
  std::chrono::steady_clock::time_point last_cmd_time_;
  bool has_cmd_ = false;
  bool watchdog_warned_ = false;

  // Pre-allocated LiDAR buffers
  std::vector<double> local_ray_dirs_;
  std::vector<double> world_ray_dirs_;
  std::vector<int> geomid_buf_;
  std::vector<mjtNum> dist_buf_;
  mjtByte geomgroup_[6] = {1, 0, 0, 0, 0, 0};

  // ROS 2 interfaces
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_state_pub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr imu_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr camera_image_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_pub_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr joint_target_sub_;

  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  std::shared_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_broadcaster_;

  rclcpp::TimerBase::SharedPtr state_timer_;
  rclcpp::TimerBase::SharedPtr lidar_timer_;
};

}  // namespace mujoco_sim
