#include "mujoco_sim_cpp/mujoco_sim_node.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "geometry_msgs/msg/transform_stamped.hpp"
#include "sensor_msgs/msg/point_field.hpp"

namespace mujoco_sim {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kLidarMinRange = 0.22;
constexpr double kLidarElevMaxDeg = 15.0;
constexpr double kLidarElevMinDeg = -65.0;

}  // namespace

MujocoSimNode::MujocoSimNode() : Node("mujoco_sim_node") {
  const std::string default_xml =
      std::string(MORPHO_REPO_ROOT) +
      "/morpho_v2/assets/anybotics_anymal_c/demo_apartment.xml";

  xml_path_ = this->declare_parameter<std::string>("xml_path", default_xml);
  keyframe_name_ = this->declare_parameter<std::string>("keyframe_name", "standing");
  start_x_ = this->declare_parameter<double>("start_x", -8.0);
  start_y_ = this->declare_parameter<double>("start_y", 0.0);
  start_yaw_ = this->declare_parameter<double>("start_yaw", 0.0);
  real_time_factor_ = this->declare_parameter<double>("real_time_factor", 1.0);
  watchdog_timeout_ms_ = this->declare_parameter<double>("watchdog_timeout_ms", 100.0);
  lidar_n_elev_ = this->declare_parameter<int>("lidar_n_elev", 16);
  lidar_n_azim_ = this->declare_parameter<int>("lidar_n_azim", 120);
  lidar_cutoff_ = this->declare_parameter<double>("lidar_cutoff", 12.0);
  lidar_rate_hz_ = this->declare_parameter<double>("lidar_rate_hz", 10.0);

  init_mujoco();
  init_lidar_rays();

  // Reliable QoS so RViz2, ros2 topic echo, and SensorDataQoS subscribers all receive cleanly
  joint_state_pub_ = this->create_publisher<sensor_msgs::msg::JointState>("/joint_states", 10);
  odom_pub_ = this->create_publisher<nav_msgs::msg::Odometry>("/odom", 10);
  imu_pub_ = this->create_publisher<sensor_msgs::msg::Imu>("/imu", 10);
  lidar_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/lidar/points", 10);

  joint_target_sub_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
      "/joint_targets",
      rclcpp::SensorDataQoS(),
      std::bind(&MujocoSimNode::on_joint_targets, this, std::placeholders::_1));

  tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
  static_tf_broadcaster_ = std::make_shared<tf2_ros::StaticTransformBroadcaster>(*this);
  publish_static_tf();

  state_timer_ = this->create_wall_timer(
      std::chrono::milliseconds(10),
      std::bind(&MujocoSimNode::publish_state, this));

  const auto lidar_period = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<double>(1.0 / std::max(lidar_rate_hz_, 1.0)));
  lidar_timer_ = this->create_wall_timer(
      lidar_period,
      std::bind(&MujocoSimNode::publish_lidar, this));

  last_cmd_time_ = std::chrono::steady_clock::now();
  running_.store(true);
  physics_thread_ = std::thread(&MujocoSimNode::physics_loop, this);

  RCLCPP_INFO(
      this->get_logger(),
      "Started mujoco_sim_node | xml=%s | dt=%.4fs (%.0f Hz) | nu=%d | lidar=%dx%d @ %.1f Hz",
      xml_path_.c_str(),
      m_->opt.timestep,
      1.0 / m_->opt.timestep,
      num_actuators_,
      lidar_n_elev_,
      lidar_n_azim_,
      lidar_rate_hz_);
}

MujocoSimNode::~MujocoSimNode() {
  running_.store(false);
  if (physics_thread_.joinable()) {
    physics_thread_.join();
  }
  if (d_lidar_) {
    mj_deleteData(d_lidar_);
    d_lidar_ = nullptr;
  }
  if (d_) {
    mj_deleteData(d_);
    d_ = nullptr;
  }
  if (m_) {
    mj_deleteModel(m_);
    m_ = nullptr;
  }
}

void MujocoSimNode::init_mujoco() {
  char err[1024] = {0};
  m_ = mj_loadXML(xml_path_.c_str(), nullptr, err, sizeof(err));
  if (!m_) {
    throw std::runtime_error(std::string("mj_loadXML failed: ") + err);
  }

  d_ = mj_makeData(m_);
  d_lidar_ = mj_makeData(m_);
  if (!d_ || !d_lidar_) {
    throw std::runtime_error("mj_makeData failed");
  }

  if (m_->nkey > 0) {
    const int key_id = mj_name2id(m_, mjOBJ_KEY, keyframe_name_.c_str());
    mj_resetDataKeyframe(m_, d_, key_id >= 0 ? key_id : 0);
  } else {
    mj_resetData(m_, d_);
  }

  // Place robot at configured start pose (preserving standing keyframe z height)
  if (m_->nq >= 7) {
    d_->qpos[0] = start_x_;
    d_->qpos[1] = start_y_;
    d_->qpos[3] = std::cos(0.5 * start_yaw_);
    d_->qpos[4] = 0.0;
    d_->qpos[5] = 0.0;
    d_->qpos[6] = std::sin(0.5 * start_yaw_);
  }

  num_actuators_ = m_->nu;
  joint_names_.resize(static_cast<size_t>(num_actuators_));
  act_qpos_adr_.resize(static_cast<size_t>(num_actuators_));
  act_dof_adr_.resize(static_cast<size_t>(num_actuators_));
  q_nom_.resize(static_cast<size_t>(num_actuators_));

  for (int a = 0; a < num_actuators_; ++a) {
    const int j_id = m_->actuator_trnid[2 * a];
    const char* j_name = mj_id2name(m_, mjOBJ_JOINT, j_id);
    const size_t idx = static_cast<size_t>(a);
    joint_names_[idx] = j_name ? std::string(j_name) : ("joint_" + std::to_string(a));
    act_qpos_adr_[idx] = m_->jnt_qposadr[j_id];
    act_dof_adr_[idx] = m_->jnt_dofadr[j_id];
    q_nom_[idx] = d_->qpos[act_qpos_adr_[idx]];
    d_->ctrl[a] = q_nom_[idx];
  }

  mj_forward(m_, d_);

  state_snap_.qpos.assign(d_->qpos, d_->qpos + m_->nq);
  state_snap_.qvel.assign(d_->qvel, d_->qvel + m_->nv);
  state_snap_.actuator_force.assign(d_->actuator_force, d_->actuator_force + m_->nu);
  state_snap_.sim_time = d_->time;
  state_snap_.step_count = 0;

  target_q_ = q_nom_;

  lidar_site_id_ = mj_name2id(m_, mjOBJ_SITE, "lidar_site");
  if (lidar_site_id_ < 0) {
    RCLCPP_WARN(this->get_logger(), "Site 'lidar_site' not found; /lidar/points disabled.");
  }
}

void MujocoSimNode::init_lidar_rays() {
  if (lidar_n_elev_ <= 0 || lidar_n_azim_ <= 0) {
    return;
  }
  const size_t nray = static_cast<size_t>(lidar_n_elev_) * static_cast<size_t>(lidar_n_azim_);
  local_ray_dirs_.resize(3 * nray);
  world_ray_dirs_.resize(3 * nray);
  geomid_buf_.assign(nray, -1);
  dist_buf_.assign(nray, 0.0);

  const double elev_max = kLidarElevMaxDeg * kPi / 180.0;
  const double elev_min = kLidarElevMinDeg * kPi / 180.0;

  size_t ray_idx = 0;
  for (int i = 0; i < lidar_n_elev_; ++i) {
    const double frac = (lidar_n_elev_ > 1)
                            ? static_cast<double>(i) / static_cast<double>(lidar_n_elev_ - 1)
                            : 0.0;
    const double elev = elev_max + frac * (elev_min - elev_max);
    const double cos_e = std::cos(elev);
    const double sin_e = std::sin(elev);

    for (int j = 0; j < lidar_n_azim_; ++j) {
      const double azim =
          -kPi + (2.0 * kPi * static_cast<double>(j)) / static_cast<double>(lidar_n_azim_);
      local_ray_dirs_[3 * ray_idx + 0] = cos_e * std::cos(azim);
      local_ray_dirs_[3 * ray_idx + 1] = cos_e * std::sin(azim);
      local_ray_dirs_[3 * ray_idx + 2] = sin_e;
      ++ray_idx;
    }
  }
}

void MujocoSimNode::publish_static_tf() {
  if (lidar_site_id_ < 0) {
    return;
  }
  geometry_msgs::msg::TransformStamped tf_msg;
  tf_msg.header.stamp = this->get_clock()->now();
  tf_msg.header.frame_id = "base";
  tf_msg.child_frame_id = "lidar_link";

  const mjtNum* p = &m_->site_pos[3 * lidar_site_id_];
  const mjtNum* q = &m_->site_quat[4 * lidar_site_id_];  // MuJoCo [w, x, y, z]

  tf_msg.transform.translation.x = p[0];
  tf_msg.transform.translation.y = p[1];
  tf_msg.transform.translation.z = p[2];
  tf_msg.transform.rotation.w = q[0];
  tf_msg.transform.rotation.x = q[1];
  tf_msg.transform.rotation.y = q[2];
  tf_msg.transform.rotation.z = q[3];

  static_tf_broadcaster_->sendTransform(tf_msg);
}

void MujocoSimNode::on_joint_targets(const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
  if (msg->data.size() != static_cast<size_t>(num_actuators_)) {
    RCLCPP_WARN_THROTTLE(
        this->get_logger(),
        *this->get_clock(),
        2000,
        "Ignoring /joint_targets of size %zu (expected %d)",
        msg->data.size(),
        num_actuators_);
    return;
  }
  std::lock_guard<std::mutex> lock(cmd_mutex_);
  std::copy(msg->data.begin(), msg->data.end(), target_q_.begin());
  last_cmd_time_ = std::chrono::steady_clock::now();
  has_cmd_ = true;
  watchdog_warned_ = false;
}

void MujocoSimNode::physics_loop() {
  const double dt_sec = m_->opt.timestep / std::max(real_time_factor_, 0.05);
  const auto step_dur = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(dt_sec));

  auto next_tick = std::chrono::steady_clock::now();

  while (running_.load(std::memory_order_relaxed)) {
    const auto now = std::chrono::steady_clock::now();

    // 1. Copy target joint positions with 100 ms safety watchdog
    {
      std::lock_guard<std::mutex> lock(cmd_mutex_);
      const double age_ms =
          std::chrono::duration<double, std::milli>(now - last_cmd_time_).count();
      const bool fresh = has_cmd_ && (age_ms <= watchdog_timeout_ms_);
      if (fresh) {
        std::copy(target_q_.begin(), target_q_.end(), d_->ctrl);
      } else {
        if (has_cmd_ && !watchdog_warned_) {
          watchdog_warned_ = true;
          RCLCPP_WARN(
              this->get_logger(),
              "Watchdog triggered (%.1f ms without /joint_targets) -> holding q_nom",
              age_ms);
        }
        std::copy(q_nom_.begin(), q_nom_.end(), d_->ctrl);
      }
    }

    // 2. Step native MuJoCo <position> physics
    mj_step(m_, d_);

    // 3. Publish immutable snapshot under short mutex lock
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      std::copy(d_->qpos, d_->qpos + m_->nq, state_snap_.qpos.begin());
      std::copy(d_->qvel, d_->qvel + m_->nv, state_snap_.qvel.begin());
      std::copy(
          d_->actuator_force,
          d_->actuator_force + m_->nu,
          state_snap_.actuator_force.begin());
      state_snap_.sim_time = d_->time;
      state_snap_.step_count += 1;
    }

    // 4. Pace to real-time factor
    next_tick += step_dur;
    const auto after = std::chrono::steady_clock::now();
    if (after > next_tick + 5 * step_dur) {
      next_tick = after;
    }
    std::this_thread::sleep_until(next_tick);
  }
}

void MujocoSimNode::publish_state() {
  RobotStateSnapshot snap;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    snap = state_snap_;
  }

  const auto stamp = this->get_clock()->now();

  // 1. /joint_states
  sensor_msgs::msg::JointState js;
  js.header.stamp = stamp;
  js.name = joint_names_;
  js.position.resize(static_cast<size_t>(num_actuators_));
  js.velocity.resize(static_cast<size_t>(num_actuators_));
  js.effort.resize(static_cast<size_t>(num_actuators_));
  for (int a = 0; a < num_actuators_; ++a) {
    const size_t idx = static_cast<size_t>(a);
    js.position[idx] = snap.qpos[static_cast<size_t>(act_qpos_adr_[idx])];
    js.velocity[idx] = snap.qvel[static_cast<size_t>(act_dof_adr_[idx])];
    js.effort[idx] = snap.actuator_force[idx];
  }
  joint_state_pub_->publish(js);

  if (snap.qpos.size() < 7 || snap.qvel.size() < 6) {
    return;
  }

  // MuJoCo quaternion is [w, x, y, z] -> Eigen::Quaterniond(w, x, y, z)
  const Eigen::Quaterniond q_wb(snap.qpos[3], snap.qpos[4], snap.qpos[5], snap.qpos[6]);
  const Eigen::Quaterniond q_norm = q_wb.normalized();
  const Eigen::Matrix3d R_wb = q_norm.toRotationMatrix();

  // MuJoCo freejoint qvel[0:3] is world linear velocity; qvel[3:6] is body angular velocity
  const Eigen::Vector3d v_world(snap.qvel[0], snap.qvel[1], snap.qvel[2]);
  const Eigen::Vector3d v_body = R_wb.transpose() * v_world;
  const Eigen::Vector3d omega_body(snap.qvel[3], snap.qvel[4], snap.qvel[5]);
  const Eigen::Vector3d specific_force = R_wb.transpose() * Eigen::Vector3d(0.0, 0.0, 9.81);

  // 2. /odom
  nav_msgs::msg::Odometry odom;
  odom.header.stamp = stamp;
  odom.header.frame_id = "odom";
  odom.child_frame_id = "base";
  odom.pose.pose.position.x = snap.qpos[0];
  odom.pose.pose.position.y = snap.qpos[1];
  odom.pose.pose.position.z = snap.qpos[2];
  odom.pose.pose.orientation.w = q_norm.w();
  odom.pose.pose.orientation.x = q_norm.x();
  odom.pose.pose.orientation.y = q_norm.y();
  odom.pose.pose.orientation.z = q_norm.z();
  odom.twist.twist.linear.x = v_body.x();
  odom.twist.twist.linear.y = v_body.y();
  odom.twist.twist.linear.z = v_body.z();
  odom.twist.twist.angular.x = omega_body.x();
  odom.twist.twist.angular.y = omega_body.y();
  odom.twist.twist.angular.z = omega_body.z();
  odom_pub_->publish(odom);

  // 3. /imu
  sensor_msgs::msg::Imu imu;
  imu.header.stamp = stamp;
  imu.header.frame_id = "base";
  imu.orientation = odom.pose.pose.orientation;
  imu.angular_velocity = odom.twist.twist.angular;
  imu.linear_acceleration.x = specific_force.x();
  imu.linear_acceleration.y = specific_force.y();
  imu.linear_acceleration.z = specific_force.z();
  imu_pub_->publish(imu);

  // 4. TF odom -> base
  geometry_msgs::msg::TransformStamped tf_msg;
  tf_msg.header.stamp = stamp;
  tf_msg.header.frame_id = "odom";
  tf_msg.child_frame_id = "base";
  tf_msg.transform.translation.x = snap.qpos[0];
  tf_msg.transform.translation.y = snap.qpos[1];
  tf_msg.transform.translation.z = snap.qpos[2];
  tf_msg.transform.rotation = odom.pose.pose.orientation;
  tf_broadcaster_->sendTransform(tf_msg);
}

void MujocoSimNode::publish_lidar() {
  if (lidar_site_id_ < 0 || local_ray_dirs_.empty()) {
    return;
  }

  // Copy qpos snapshot into dedicated d_lidar_ so physics_thread_ is never blocked by raycasting
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    std::copy(state_snap_.qpos.begin(), state_snap_.qpos.end(), d_lidar_->qpos);
  }
  mj_kinematics(m_, d_lidar_);

  const mjtNum* site_pos = &d_lidar_->site_xpos[3 * lidar_site_id_];
  const mjtNum* site_mat = &d_lidar_->site_xmat[9 * lidar_site_id_];  // row-major 3x3
  const size_t nray = geomid_buf_.size();

  for (size_t k = 0; k < nray; ++k) {
    const double lx = local_ray_dirs_[3 * k + 0];
    const double ly = local_ray_dirs_[3 * k + 1];
    const double lz = local_ray_dirs_[3 * k + 2];
    world_ray_dirs_[3 * k + 0] = site_mat[0] * lx + site_mat[1] * ly + site_mat[2] * lz;
    world_ray_dirs_[3 * k + 1] = site_mat[3] * lx + site_mat[4] * ly + site_mat[5] * lz;
    world_ray_dirs_[3 * k + 2] = site_mat[6] * lx + site_mat[7] * ly + site_mat[8] * lz;
  }

  // geomgroup_ = {1,0,0,0,0,0} hits only world/stairs/walls (group=0), ignoring ANYmal geoms
  mj_multiRay(
      m_,
      d_lidar_,
      site_pos,
      world_ray_dirs_.data(),
      geomgroup_,
      1,
      -1,
      geomid_buf_.data(),
      dist_buf_.data(),
      nullptr,
      static_cast<int>(nray),
      lidar_cutoff_);

  size_t valid_count = 0;
  for (size_t k = 0; k < nray; ++k) {
    if (geomid_buf_[k] >= 0 && dist_buf_[k] > kLidarMinRange && dist_buf_[k] < lidar_cutoff_) {
      ++valid_count;
    }
  }

  sensor_msgs::msg::PointCloud2 cloud;
  cloud.header.stamp = this->get_clock()->now();
  cloud.header.frame_id = "lidar_link";
  cloud.height = 1;
  cloud.width = static_cast<uint32_t>(valid_count);
  cloud.is_bigendian = false;
  cloud.is_dense = true;
  cloud.point_step = 12;  // 3 x float32 (x, y, z)
  cloud.row_step = cloud.point_step * cloud.width;

  cloud.fields.resize(3);
  const char* names[3] = {"x", "y", "z"};
  for (uint32_t f = 0; f < 3; ++f) {
    cloud.fields[f].name = names[f];
    cloud.fields[f].offset = f * 4;
    cloud.fields[f].datatype = sensor_msgs::msg::PointField::FLOAT32;
    cloud.fields[f].count = 1;
  }

  cloud.data.resize(static_cast<size_t>(cloud.row_step));
  uint8_t* ptr = cloud.data.data();
  for (size_t k = 0; k < nray; ++k) {
    const double d = dist_buf_[k];
    if (geomid_buf_[k] >= 0 && d > kLidarMinRange && d < lidar_cutoff_) {
      const float pt[3] = {
          static_cast<float>(d * local_ray_dirs_[3 * k + 0]),
          static_cast<float>(d * local_ray_dirs_[3 * k + 1]),
          static_cast<float>(d * local_ray_dirs_[3 * k + 2]),
      };
      std::memcpy(ptr, pt, sizeof(pt));
      ptr += sizeof(pt);
    }
  }

  lidar_pub_->publish(cloud);
}

}  // namespace mujoco_sim
