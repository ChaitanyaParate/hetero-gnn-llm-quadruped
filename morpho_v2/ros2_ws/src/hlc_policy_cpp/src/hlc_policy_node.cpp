#include "hlc_policy_cpp/hlc_policy_node.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#include "geometry_msgs/msg/point.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "std_msgs/msg/color_rgba.hpp"
#include "tf2/exceptions.h"
#include "visualization_msgs/msg/marker.hpp"

namespace hlc_policy {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;

}  // namespace

HlcPolicyNode::HlcPolicyNode() : Node("hlc_policy_node") {
  const std::string default_onnx =
      std::string(MORPHO_REPO_ROOT) + "/morpho_v2/exported/high_level_hlc.onnx";

  const std::string onnx_path = this->declare_parameter<std::string>("onnx_path", default_onnx);
  const double control_rate_hz = this->declare_parameter<double>("control_rate_hz", 10.0);
  odom_frame_ = this->declare_parameter<std::string>("odom_frame", "odom");
  base_frame_ = this->declare_parameter<std::string>("base_frame", "base");
  nominal_base_z_ =
      static_cast<float>(this->declare_parameter<double>("nominal_base_z", 0.53));
  min_wall_z_ = static_cast<float>(this->declare_parameter<double>("min_wall_z", 0.26));
  max_wall_z_ = static_cast<float>(this->declare_parameter<double>("max_wall_z", 1.50));
  publish_cmd_vel_ = this->declare_parameter<bool>("publish_cmd_vel", true);
  safety_cfg_.enabled = this->declare_parameter<bool>("enable_safety_filter", true);

  const std::string default_mode = this->declare_parameter<std::string>("default_mode", "STOP");
  const float default_speed =
      static_cast<float>(this->declare_parameter<double>("default_speed", 0.85));
  intent_.speed_scale = std::clamp(default_speed, 0.3f, 1.0f);
  if (!HlcIntent::parse_mode_string(default_mode, intent_.mode)) {
    RCLCPP_WARN(
        this->get_logger(),
        "Unknown default_mode '%s'; defaulting to STOP",
        default_mode.c_str());
    intent_.mode = IntentMode::Stop;
  }

  ego_grid_buf_.assign(kEgoTotalSize, 0.0f);
  runner_ = std::make_unique<HlcOnnxRunner>(onnx_path, 1);

  tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

  odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
      "/odom",
      rclcpp::SensorDataQoS(),
      std::bind(&HlcPolicyNode::on_odom, this, std::placeholders::_1));

  ego_grid_sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
      "/elevation_map/ego_grid",
      10,
      std::bind(&HlcPolicyNode::on_ego_grid, this, std::placeholders::_1));

  lidar_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
      "/lidar/points",
      rclcpp::SensorDataQoS(),
      std::bind(&HlcPolicyNode::on_lidar, this, std::placeholders::_1));

  intent_sub_ = this->create_subscription<std_msgs::msg::String>(
      "/hlc/intent",
      10,
      std::bind(&HlcPolicyNode::on_intent, this, std::placeholders::_1));

  cmd_vel_pub_ = this->create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);
  affordance_pub_ = this->create_publisher<std_msgs::msg::String>("/hlc/affordances", 10);
  marker_pub_ =
      this->create_publisher<visualization_msgs::msg::MarkerArray>("/hlc/debug_markers", 10);

  const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<double>(1.0 / std::max(control_rate_hz, 1.0)));
  control_timer_ = this->create_wall_timer(
      period,
      std::bind(&HlcPolicyNode::control_step, this));

  RCLCPP_INFO(
      this->get_logger(),
      "Started hlc_policy_node | rate=%.1f Hz | mode=%s | publish_cmd_vel=%s | onnx=%s",
      control_rate_hz,
      HlcIntent::mode_name(intent_.mode),
      publish_cmd_vel_ ? "true" : "false",
      onnx_path.c_str());
}

void HlcPolicyNode::on_odom(const nav_msgs::msg::Odometry::SharedPtr msg) {
  const auto& p = msg->pose.pose.position;
  const auto& q = msg->pose.pose.orientation;
  const auto& tw = msg->twist.twist;

  robot_x_ = static_cast<float>(p.x);
  robot_y_ = static_cast<float>(p.y);
  robot_z_ = static_cast<float>(p.z);

  const double sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z);
  const double cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y);
  robot_roll_ = static_cast<float>(std::atan2(sinr_cosp, cosr_cosp));

  const double sinp = std::clamp(2.0 * (q.w * q.y - q.z * q.x), -1.0, 1.0);
  robot_pitch_ = static_cast<float>(std::asin(sinp));

  const double siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
  const double cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
  robot_yaw_ = static_cast<float>(std::atan2(siny_cosp, cosy_cosp));

  vx_body_ = static_cast<float>(tw.linear.x);
  vy_body_ = static_cast<float>(tw.linear.y);
  vw_body_ = static_cast<float>(tw.angular.z);
  has_odom_ = true;
}

void HlcPolicyNode::on_ego_grid(const std_msgs::msg::Float32MultiArray::SharedPtr msg) {
  if (msg->data.size() != kEgoTotalSize) {
    RCLCPP_WARN_THROTTLE(
        this->get_logger(),
        *this->get_clock(),
        2000,
        "Ignoring /elevation_map/ego_grid with size %zu (expected %zu)",
        msg->data.size(),
        kEgoTotalSize);
    return;
  }
  std::copy(msg->data.begin(), msg->data.end(), ego_grid_buf_.begin());
  has_ego_grid_ = true;
}

void HlcPolicyNode::on_lidar(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
  if (!has_odom_) {
    return;
  }

  geometry_msgs::msg::TransformStamped tf;
  try {
    tf = tf_buffer_->lookupTransform(
        odom_frame_,
        msg->header.frame_id,
        msg->header.stamp,
        rclcpp::Duration::from_seconds(0.02));
  } catch (const tf2::TransformException&) {
    try {
      const rclcpp::Time latest(0, 0, this->get_clock()->get_clock_type());
      tf = tf_buffer_->lookupTransform(odom_frame_, msg->header.frame_id, latest);
    } catch (const tf2::TransformException& ex) {
      RCLCPP_WARN_THROTTLE(
          this->get_logger(),
          *this->get_clock(),
          2000,
          "TF lookup %s <- %s failed: %s",
          odom_frame_.c_str(),
          msg->header.frame_id.c_str(),
          ex.what());
      return;
    }
  }

  int off_x = -1;
  int off_y = -1;
  int off_z = -1;
  for (const auto& field : msg->fields) {
    if (field.name == "x") off_x = static_cast<int>(field.offset);
    if (field.name == "y") off_y = static_cast<int>(field.offset);
    if (field.name == "z") off_z = static_cast<int>(field.offset);
  }
  if (off_x < 0 || off_y < 0 || off_z < 0 || msg->point_step < 12) {
    return;
  }

  const Eigen::Vector3d t(
      tf.transform.translation.x,
      tf.transform.translation.y,
      tf.transform.translation.z);
  const Eigen::Quaterniond q(
      tf.transform.rotation.w,
      tf.transform.rotation.x,
      tf.transform.rotation.y,
      tf.transform.rotation.z);
  const Eigen::Matrix3d R = q.normalized().toRotationMatrix();

  const size_t num_pts = static_cast<size_t>(msg->width) * static_cast<size_t>(msg->height);
  world_lidar_pts_.clear();
  world_lidar_pts_.reserve(num_pts);

  const uint8_t* data_ptr = msg->data.data();
  const size_t step = static_cast<size_t>(msg->point_step);
  for (size_t i = 0; i < num_pts; ++i) {
    const uint8_t* p = data_ptr + i * step;
    float lx = 0.0f;
    float ly = 0.0f;
    float lz = 0.0f;
    std::memcpy(&lx, p + off_x, sizeof(float));
    std::memcpy(&ly, p + off_y, sizeof(float));
    std::memcpy(&lz, p + off_z, sizeof(float));
    if (!std::isfinite(lx) || !std::isfinite(ly) || !std::isfinite(lz)) {
      continue;
    }
    const Eigen::Vector3d pw = R * Eigen::Vector3d(lx, ly, lz) + t;
    world_lidar_pts_.emplace_back(
        static_cast<float>(pw.x()),
        static_cast<float>(pw.y()),
        static_cast<float>(pw.z()));
  }
}

void HlcPolicyNode::on_intent(const std_msgs::msg::String::SharedPtr msg) {
  HlcIntent next = intent_;
  if (!HlcIntent::parse_intent_json(msg->data, next)) {
    RCLCPP_WARN(
        this->get_logger(),
        "Failed to parse /hlc/intent payload: '%s'",
        msg->data.c_str());
    return;
  }
  const bool mode_changed = (next.mode != intent_.mode);
  intent_ = next;
  if (mode_changed) {
    RCLCPP_INFO(
        this->get_logger(),
        "HLC intent -> %s (dx=%.2f, dy=%.2f, turn=%.2f, speed=%.2f)",
        HlcIntent::mode_name(intent_.mode),
        static_cast<double>(intent_.des_dx),
        static_cast<double>(intent_.des_dy),
        static_cast<double>(intent_.des_turn),
        static_cast<double>(intent_.speed_scale));
  }
}

void HlcPolicyNode::control_step() {
  if (!has_odom_ || !has_ego_grid_) {
    if (publish_cmd_vel_) {
      cmd_vel_pub_->publish(geometry_msgs::msg::Twist{});
    }
    return;
  }

  // Rotate cached world LiDAR points into yaw-aligned horizontal robot frame
  const float cy = std::cos(robot_yaw_);
  const float sy = std::sin(robot_yaw_);
  const float z_ground = robot_z_ - nominal_base_z_;
  body_lidar_pts_.clear();
  body_lidar_pts_.reserve(world_lidar_pts_.size());
  for (const auto& pw : world_lidar_pts_) {
    const float dx = pw.x() - robot_x_;
    const float dy = pw.y() - robot_y_;
    const float lx = cy * dx + sy * dy;
    const float ly = -sy * dx + cy * dy;
    const float z_rel = pw.z() - z_ground;
    body_lidar_pts_.emplace_back(lx, ly, z_rel);
  }

  const std::array<float, kNumPolarRays> polar_rays =
      compute_polar_rays(ego_grid_buf_, body_lidar_pts_, min_wall_z_, max_wall_z_);

  const std::array<float, kProprioDim> proprio = {
      vx_body_, vy_body_, vw_body_, prev_cmd_[0], prev_cmd_[1], prev_cmd_[2]};

  HlcOutput out = runner_->infer(ego_grid_buf_, polar_rays, proprio, intent_);
  bool on_stair_gov = false;
  out.cmd_vel = apply_safety_filter(
      out.cmd_vel,
      prev_cmd_,
      ego_grid_buf_,
      polar_rays,
      robot_roll_,
      robot_pitch_,
      safety_cfg_,
      &on_stair_gov);
  prev_cmd_ = out.cmd_vel;

  if (publish_cmd_vel_) {
    geometry_msgs::msg::Twist cmd_msg;
    cmd_msg.linear.x = static_cast<double>(out.cmd_vel[0]);
    cmd_msg.linear.y = static_cast<double>(out.cmd_vel[1]);
    cmd_msg.angular.z = static_cast<double>(out.cmd_vel[2]);
    cmd_vel_pub_->publish(cmd_msg);
  }

  std_msgs::msg::String aff_msg;
  aff_msg.data = out.to_affordance_json(intent_);
  affordance_pub_->publish(aff_msg);

  float min_ray_norm = 1.0f;
  for (float r : polar_rays) {
    min_ray_norm = std::min(min_ray_norm, r);
  }
  const float min_ray_m = min_ray_norm * kPolarMaxRange;
  RCLCPP_INFO_THROTTLE(
      this->get_logger(),
      *this->get_clock(),
      2000,
      "HLC [%s] | cmd=(%+.2f, %+.2f, %+.2f) | min_ray=%.2fm | stair_gov=%d | clear(F/L/R/B)=%d%d%d%d stair(F/L/R)=%d%d%d blk=%d",
      HlcIntent::mode_name(intent_.mode),
      static_cast<double>(out.cmd_vel[0]),
      static_cast<double>(out.cmd_vel[1]),
      static_cast<double>(out.cmd_vel[2]),
      static_cast<double>(min_ray_m),
      on_stair_gov ? 1 : 0,
      out.affordances[0] >= 0.5f ? 1 : 0,
      out.affordances[1] >= 0.5f ? 1 : 0,
      out.affordances[2] >= 0.5f ? 1 : 0,
      out.affordances[3] >= 0.5f ? 1 : 0,
      out.affordances[4] >= 0.5f ? 1 : 0,
      out.affordances[5] >= 0.5f ? 1 : 0,
      out.affordances[6] >= 0.5f ? 1 : 0,
      out.affordances[7] >= 0.5f ? 1 : 0);

  publish_debug_markers(polar_rays, out);
}

void HlcPolicyNode::publish_debug_markers(
    const std::array<float, kNumPolarRays>& polar_rays,
    const HlcOutput& out) {
  const auto stamp = this->get_clock()->now();
  visualization_msgs::msg::MarkerArray arr;
  arr.markers.reserve(2);

  // 1. 36-ray polar obstacle ring in base frame
  visualization_msgs::msg::Marker ring;
  ring.header.stamp = stamp;
  ring.header.frame_id = base_frame_;
  ring.ns = "hlc_polar_ring";
  ring.id = 0;
  ring.type = visualization_msgs::msg::Marker::LINE_LIST;
  ring.action = visualization_msgs::msg::Marker::ADD;
  ring.scale.x = 0.025;
  ring.pose.orientation.w = 1.0;

  ring.points.reserve(static_cast<size_t>(kNumPolarRays * 2));
  ring.colors.reserve(static_cast<size_t>(kNumPolarRays * 2));
  for (int i = 0; i < kNumPolarRays; ++i) {
    const float ang = static_cast<float>(i) * (kTwoPi / static_cast<float>(kNumPolarRays));
    const float dist = polar_rays[static_cast<size_t>(i)] * kPolarMaxRange;

    geometry_msgs::msg::Point p0;
    p0.x = 0.0;
    p0.y = 0.0;
    p0.z = 0.05;
    geometry_msgs::msg::Point p1;
    p1.x = static_cast<double>(dist * std::cos(ang));
    p1.y = static_cast<double>(dist * std::sin(ang));
    p1.z = 0.05;

    std_msgs::msg::ColorRGBA col;
    col.a = 0.75f;
    if (dist < 1.2f) {
      col.r = 0.95f; col.g = 0.25f; col.b = 0.20f;
    } else if (dist < 2.5f) {
      col.r = 0.95f; col.g = 0.65f; col.b = 0.15f;
    } else {
      col.r = 0.35f; col.g = 0.70f; col.b = 0.95f;
    }

    ring.points.push_back(p0);
    ring.points.push_back(p1);
    ring.colors.push_back(col);
    ring.colors.push_back(col);
  }
  arr.markers.push_back(ring);

  // 2. Yellow commanded velocity arrow (vx, vy)
  visualization_msgs::msg::Marker arrow;
  arrow.header.stamp = stamp;
  arrow.header.frame_id = base_frame_;
  arrow.ns = "hlc_cmd_vel";
  arrow.id = 1;
  arrow.type = visualization_msgs::msg::Marker::ARROW;
  arrow.action = visualization_msgs::msg::Marker::ADD;
  arrow.pose.orientation.w = 1.0;

  const float speed = std::hypot(out.cmd_vel[0], out.cmd_vel[1]);
  arrow.scale.x = 0.06;
  arrow.scale.y = 0.12;
  arrow.scale.z = 0.16;
  arrow.color.r = 1.0f;
  arrow.color.g = 0.85f;
  arrow.color.b = 0.15f;
  arrow.color.a = (speed > 0.03f) ? 0.95f : 0.25f;

  geometry_msgs::msg::Point a0;
  a0.x = 0.0;
  a0.y = 0.0;
  a0.z = 0.35;
  geometry_msgs::msg::Point a1;
  a1.x = static_cast<double>((speed > 0.03f ? 0.0f : 0.15f) + 1.5f * out.cmd_vel[0]);
  a1.y = static_cast<double>(1.5f * out.cmd_vel[1]);
  a1.z = 0.35;
  arrow.points.push_back(a0);
  arrow.points.push_back(a1);
  arr.markers.push_back(arrow);

  marker_pub_->publish(arr);
}

}  // namespace hlc_policy
