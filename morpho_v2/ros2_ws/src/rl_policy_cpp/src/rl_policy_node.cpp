#include "rl_policy_cpp/rl_policy_node.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <chrono>
#include <cmath>

namespace rl_policy {

RlPolicyNode::RlPolicyNode() : Node("rl_policy_node") {
  const std::string default_xml =
      std::string(MORPHO_REPO_ROOT) +
      "/morpho_v2/assets/anybotics_anymal_c/anymal_c_v2.xml";
  const std::string default_onnx =
      std::string(MORPHO_REPO_ROOT) + "/morpho_v2/exported/policy.onnx";

  const std::string xml_path = this->declare_parameter<std::string>("xml_path", default_xml);
  const std::string keyframe_name = this->declare_parameter<std::string>("keyframe_name", "standing");
  const std::string onnx_path = this->declare_parameter<std::string>("onnx_path", default_onnx);
  const double control_rate_hz = this->declare_parameter<double>("control_rate_hz", 50.0);
  cmd_timeout_s_ = this->declare_parameter<double>("cmd_timeout_s", 0.0);

  cfg_.action_scale = static_cast<float>(this->declare_parameter<double>("action_scale", 0.5));
  cfg_.action_clip = static_cast<float>(this->declare_parameter<double>("action_clip", 2.5));
  cfg_.action_filter_alpha =
      static_cast<float>(this->declare_parameter<double>("action_filter_alpha", 0.6));

  // Build static metric kinematic graph straight from MJCF XML
  graph_ = morpho_graph::MjcfGraphBuilder::from_mjcf(xml_path, keyframe_name);
  const int J = graph_.num_joints;

  for (int i = 0; i < J; ++i) {
    name_to_idx_[graph_.joint_names[static_cast<size_t>(i)]] = i;
  }

  buffers_.resize(J, cfg_.history_len, cfg_.terrain_dim);
  joint_pos_.assign(static_cast<size_t>(J), 0.0f);
  joint_vel_.assign(static_cast<size_t>(J), 0.0f);
  terrain_scan_.assign(static_cast<size_t>(cfg_.terrain_dim), 0.0f);
  frames_flat_.assign(static_cast<size_t>(cfg_.history_len * (6 + 3 * J)), 0.0f);
  last_action_.assign(static_cast<size_t>(J), 0.0f);
  target_msg_.data.assign(static_cast<size_t>(J), 0.0);

  runner_ = std::make_unique<OnnxPolicyRunner>(onnx_path, 1);
  last_cmd_stamp_ = this->get_clock()->now();

  joint_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states",
      rclcpp::SensorDataQoS(),
      std::bind(&RlPolicyNode::on_joint_states, this, std::placeholders::_1));

  imu_sub_ = this->create_subscription<sensor_msgs::msg::Imu>(
      "/imu",
      rclcpp::SensorDataQoS(),
      std::bind(&RlPolicyNode::on_imu, this, std::placeholders::_1));

  terrain_sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
      "/elevation_map/heightscan",
      rclcpp::SensorDataQoS(),
      std::bind(&RlPolicyNode::on_heightscan, this, std::placeholders::_1));

  cmd_sub_ = this->create_subscription<geometry_msgs::msg::Twist>(
      "/cmd_vel",
      rclcpp::SensorDataQoS(),
      std::bind(&RlPolicyNode::on_cmd_vel, this, std::placeholders::_1));

  target_pub_ =
      this->create_publisher<std_msgs::msg::Float64MultiArray>("/joint_targets", 10);

  const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<double>(1.0 / std::max(control_rate_hz, 1.0)));
  control_timer_ = this->create_wall_timer(
      period,
      std::bind(&RlPolicyNode::control_step, this));

  RCLCPP_INFO(
      this->get_logger(),
      "Started rl_policy_node | J=%d (N=%d) | rate=%.0f Hz | onnx=%s",
      J,
      graph_.num_nodes,
      control_rate_hz,
      onnx_path.c_str());
}

void RlPolicyNode::on_joint_states(const sensor_msgs::msg::JointState::SharedPtr msg) {
  int matched = 0;
  for (size_t i = 0; i < msg->name.size(); ++i) {
    const auto it = name_to_idx_.find(msg->name[i]);
    if (it == name_to_idx_.end()) {
      continue;
    }
    const size_t dst = static_cast<size_t>(it->second);
    if (i < msg->position.size()) {
      joint_pos_[dst] = static_cast<float>(msg->position[i]);
    }
    if (i < msg->velocity.size()) {
      joint_vel_[dst] = static_cast<float>(msg->velocity[i]);
    }
    ++matched;
  }
  if (matched == graph_.num_joints) {
    has_joints_ = true;
  }
}

void RlPolicyNode::on_imu(const sensor_msgs::msg::Imu::SharedPtr msg) {
  const auto& q_msg = msg->orientation;
  const Eigen::Quaterniond q_wb(q_msg.w, q_msg.x, q_msg.y, q_msg.z);
  const Eigen::Vector3d g_b =
      q_wb.normalized().toRotationMatrix().transpose() * Eigen::Vector3d(0.0, 0.0, -1.0);

  g_b_[0] = static_cast<float>(g_b.x());
  g_b_[1] = static_cast<float>(g_b.y());
  g_b_[2] = static_cast<float>(g_b.z());

  omega_b_[0] = static_cast<float>(msg->angular_velocity.x);
  omega_b_[1] = static_cast<float>(msg->angular_velocity.y);
  omega_b_[2] = static_cast<float>(msg->angular_velocity.z);
  has_imu_ = true;
}

void RlPolicyNode::on_heightscan(const std_msgs::msg::Float32MultiArray::SharedPtr msg) {
  if (static_cast<int>(msg->data.size()) == cfg_.terrain_dim) {
    std::copy(msg->data.begin(), msg->data.end(), terrain_scan_.begin());
    has_terrain_ = true;
  }
}

void RlPolicyNode::on_cmd_vel(const geometry_msgs::msg::Twist::SharedPtr msg) {
  cmd_[0] = std::clamp(static_cast<float>(msg->linear.x), -0.6f, 1.0f);
  cmd_[1] = std::clamp(static_cast<float>(msg->linear.y), -0.5f, 0.5f);
  cmd_[2] = std::clamp(static_cast<float>(msg->angular.z), -1.0f, 1.0f);
  last_cmd_stamp_ = this->get_clock()->now();
  has_cmd_ = true;
}

void RlPolicyNode::control_step() {
  if (!has_joints_ || !has_imu_) {
    return;
  }

  std::array<float, 3> active_cmd = cmd_;
  if (cmd_timeout_s_ > 0.0 && has_cmd_) {
    const double age_s = (this->get_clock()->now() - last_cmd_stamp_).seconds();
    if (age_s > cmd_timeout_s_) {
      active_cmd = {0.0f, 0.0f, 0.0f};
    }
  }

  // Exact frame order matching demo_stairs_avoidance.py:
  //   [g_b(3), omega_b * 0.25 (3), q - q_nom (J), q_dot * 0.05 (J), last_action (J)]
  const int J = graph_.num_joints;
  const int frame_stride = 6 + 3 * J;
  std::vector<float> frame(static_cast<size_t>(frame_stride));

  for (int k = 0; k < 3; ++k) {
    frame[static_cast<size_t>(k)] = std::clamp(g_b_[static_cast<size_t>(k)], -20.0f, 20.0f);
    frame[static_cast<size_t>(3 + k)] =
        std::clamp(omega_b_[static_cast<size_t>(k)] * 0.25f, -20.0f, 20.0f);
  }
  for (int j = 0; j < J; ++j) {
    const size_t idx = static_cast<size_t>(j);
    frame[static_cast<size_t>(6 + j)] =
        std::clamp(joint_pos_[idx] - graph_.q_nom[idx], -20.0f, 20.0f);
    frame[static_cast<size_t>(6 + J + j)] =
        std::clamp(joint_vel_[idx] * 0.05f, -20.0f, 20.0f);
    frame[static_cast<size_t>(6 + 2 * J + j)] =
        std::clamp(last_action_[idx], -20.0f, 20.0f);
  }

  if (!history_initialized_) {
    for (int t = 0; t < cfg_.history_len; ++t) {
      std::copy(frame.begin(), frame.end(), frames_flat_.begin() + t * frame_stride);
    }
    history_initialized_ = true;
  } else {
    // Shift older frames right: t=1 -> t=2, t=0 -> t=1, new frame -> t=0
    for (int t = cfg_.history_len - 1; t > 0; --t) {
      std::copy(
          frames_flat_.begin() + (t - 1) * frame_stride,
          frames_flat_.begin() + t * frame_stride,
          frames_flat_.begin() + t * frame_stride);
    }
    std::copy(frame.begin(), frame.end(), frames_flat_.begin());
  }

  const auto t0 = std::chrono::steady_clock::now();
  const std::vector<float> raw_action =
      runner_->infer(graph_, buffers_, frames_flat_, active_cmd, terrain_scan_);
  const double inf_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  const float alpha = cfg_.action_filter_alpha;
  for (int j = 0; j < J; ++j) {
    const size_t idx = static_cast<size_t>(j);
    const float clipped = std::clamp(raw_action[idx], -cfg_.action_clip, cfg_.action_clip);
    const float filtered = alpha * clipped + (1.0f - alpha) * last_action_[idx];
    last_action_[idx] = filtered;
    target_msg_.data[idx] = static_cast<double>(graph_.q_nom[idx] + cfg_.action_scale * filtered);
  }
  target_pub_->publish(target_msg_);

  accum_inf_ms_ += inf_ms;
  ++inf_count_;
  RCLCPP_INFO_THROTTLE(
      this->get_logger(),
      *this->get_clock(),
      2000,
      "cmd=(%+.2f, %+.2f, %+.2f) | ort=%.3f ms | terrain=%s",
      static_cast<double>(active_cmd[0]),
      static_cast<double>(active_cmd[1]),
      static_cast<double>(active_cmd[2]),
      accum_inf_ms_ / std::max(inf_count_, 1),
      has_terrain_ ? "LIVE_9x7" : "FLAT_FALLBACK");
}

}  // namespace rl_policy
