#pragma once

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "geometry_msgs/msg/twist.hpp"
#include "morpho_graph_cpp/graph_builder.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rl_policy_cpp/onnx_policy_runner.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"

namespace rl_policy {

class RlPolicyNode : public rclcpp::Node {
 public:
  RlPolicyNode();

 private:
  void on_joint_states(const sensor_msgs::msg::JointState::SharedPtr msg);
  void on_imu(const sensor_msgs::msg::Imu::SharedPtr msg);
  void on_heightscan(const std_msgs::msg::Float32MultiArray::SharedPtr msg);
  void on_cmd_vel(const geometry_msgs::msg::Twist::SharedPtr msg);
  void control_step();

  PolicyConfig cfg_;
  morpho_graph::GraphSpec graph_;
  morpho_graph::ActorInputBuffers buffers_;
  std::unique_ptr<OnnxPolicyRunner> runner_;

  std::unordered_map<std::string, int> name_to_idx_;

  bool has_joints_ = false;
  bool has_imu_ = false;
  bool has_terrain_ = false;
  bool history_initialized_ = false;

  std::vector<float> joint_pos_;
  std::vector<float> joint_vel_;
  std::array<float, 3> g_b_ = {0.0f, 0.0f, -1.0f};
  std::array<float, 3> omega_b_ = {0.0f, 0.0f, 0.0f};
  std::array<float, 3> cmd_ = {0.0f, 0.0f, 0.0f};
  std::vector<float> terrain_scan_;

  std::vector<float> frames_flat_;
  std::vector<float> last_action_;
  std_msgs::msg::Float64MultiArray target_msg_;

  double cmd_timeout_s_ = 0.0;
  rclcpp::Time last_cmd_stamp_;
  bool has_cmd_ = false;

  double accum_inf_ms_ = 0.0;
  int inf_count_ = 0;

  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr terrain_sub_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr cmd_sub_;

  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr target_pub_;
  rclcpp::TimerBase::SharedPtr control_timer_;
};

}  // namespace rl_policy
