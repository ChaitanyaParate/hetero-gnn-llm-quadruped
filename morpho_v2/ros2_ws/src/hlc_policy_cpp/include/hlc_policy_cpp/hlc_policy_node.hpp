#pragma once

#include <Eigen/Core>
#include <array>
#include <memory>
#include <string>
#include <vector>

#include "geometry_msgs/msg/twist.hpp"
#include "hlc_policy_cpp/hlc_onnx_runner.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"
#include "std_msgs/msg/string.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"
#include "visualization_msgs/msg/marker_array.hpp"

namespace hlc_policy {

class HlcPolicyNode : public rclcpp::Node {
 public:
  HlcPolicyNode();

 private:
  void on_odom(const nav_msgs::msg::Odometry::SharedPtr msg);
  void on_ego_grid(const std_msgs::msg::Float32MultiArray::SharedPtr msg);
  void on_lidar(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
  void on_intent(const std_msgs::msg::String::SharedPtr msg);
  void control_step();
  void publish_debug_markers(const std::array<float, kNumPolarRays>& polar_rays,
                             const HlcOutput& out);

  std::unique_ptr<HlcOnnxRunner> runner_;
  SafetyFilterConfig safety_cfg_;

  std::string odom_frame_ = "odom";
  std::string base_frame_ = "base";
  float nominal_base_z_ = 0.53f;
  float min_wall_z_ = 0.35f;
  float max_wall_z_ = 1.50f;
  bool publish_cmd_vel_ = true;

  HlcIntent intent_;
  bool has_odom_ = false;
  bool has_ego_grid_ = false;

  float robot_x_ = 0.0f;
  float robot_y_ = 0.0f;
  float robot_z_ = 0.56f;
  float robot_roll_ = 0.0f;
  float robot_pitch_ = 0.0f;
  float robot_yaw_ = 0.0f;
  float vx_body_ = 0.0f;
  float vy_body_ = 0.0f;
  float vw_body_ = 0.0f;
  std::array<float, 3> prev_cmd_{};

  std::vector<float> ego_grid_buf_;
  std::vector<Eigen::Vector3f> world_lidar_pts_;
  std::vector<Eigen::Vector3f> body_lidar_pts_;

  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr ego_grid_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr intent_sub_;

  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr affordance_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;

  rclcpp::TimerBase::SharedPtr control_timer_;
};

}  // namespace hlc_policy
