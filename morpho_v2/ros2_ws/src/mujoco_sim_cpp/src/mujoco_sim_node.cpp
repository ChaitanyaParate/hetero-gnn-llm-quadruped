#include "mujoco_sim_cpp/mujoco_sim_node.hpp"

#include <GLFW/glfw3.h>

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdio>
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

struct ViewerUiState {
  const mjModel* m = nullptr;
  mjvCamera* cam = nullptr;
  int base_body_id = 1;
  bool left_down = false;
  bool right_down = false;
  bool mid_down = false;
  bool teleop_enabled = true;
  double speed_scale = 1.0;
  std::atomic<int>* pending_trip = nullptr;
  double last_x = 0.0;
  double last_y = 0.0;
};

void reset_tracking_camera(mjvCamera* cam, int base_body_id) {
  mjv_defaultCamera(cam);
  cam->type = mjCAMERA_TRACKING;
  cam->trackbodyid = base_body_id;
  cam->distance = 3.2;
  cam->elevation = -22.0;
  cam->azimuth = 135.0;
}

void mouse_button_cb(GLFWwindow* win, int button, int act, int mods) {
  (void)mods;
  auto* ui = static_cast<ViewerUiState*>(glfwGetWindowUserPointer(win));
  if (!ui) return;
  const bool pressed = (act == GLFW_PRESS);
  if (button == GLFW_MOUSE_BUTTON_LEFT) ui->left_down = pressed;
  if (button == GLFW_MOUSE_BUTTON_RIGHT) ui->right_down = pressed;
  if (button == GLFW_MOUSE_BUTTON_MIDDLE) ui->mid_down = pressed;
  glfwGetCursorPos(win, &ui->last_x, &ui->last_y);
}

void cursor_pos_cb(GLFWwindow* win, double xpos, double ypos) {
  auto* ui = static_cast<ViewerUiState*>(glfwGetWindowUserPointer(win));
  if (!ui || (!ui->left_down && !ui->right_down && !ui->mid_down)) return;
  const double dx = xpos - ui->last_x;
  const double dy = ypos - ui->last_y;
  ui->last_x = xpos;
  ui->last_y = ypos;

  int width = 0;
  int height = 0;
  glfwGetWindowSize(win, &width, &height);
  if (height <= 0) return;

  mjtMouse action = mjMOUSE_ROTATE_H;
  if (ui->right_down) {
    action = mjMOUSE_MOVE_H;
  } else if (ui->mid_down) {
    action = mjMOUSE_ZOOM;
  }
  mjv_moveCamera(ui->m, action, dx / height, dy / height, ui->cam);
}

void scroll_cb(GLFWwindow* win, double xoffset, double yoffset) {
  (void)xoffset;
  auto* ui = static_cast<ViewerUiState*>(glfwGetWindowUserPointer(win));
  if (!ui) return;
  mjv_moveCamera(ui->m, mjMOUSE_ZOOM, 0.0, -0.05 * yoffset, ui->cam);
}

void key_cb(GLFWwindow* win, int key, int scancode, int act, int mods) {
  (void)scancode;
  (void)mods;
  auto* ui = static_cast<ViewerUiState*>(glfwGetWindowUserPointer(win));
  if (!ui) return;
  if (act == GLFW_PRESS && key == GLFW_KEY_R) {
    reset_tracking_camera(ui->cam, ui->base_body_id);
  } else if (act == GLFW_PRESS && key == GLFW_KEY_T) {
    ui->teleop_enabled = !ui->teleop_enabled;
  } else if (act == GLFW_PRESS && key == GLFW_KEY_P) {
    if (ui->pending_trip) {
      ui->pending_trip->fetch_add(1, std::memory_order_relaxed);
    }
  } else if (
      (act == GLFW_PRESS || act == GLFW_REPEAT) &&
      (key == GLFW_KEY_EQUAL || key == GLFW_KEY_KP_ADD)) {
    ui->speed_scale = std::clamp(ui->speed_scale + 0.1, 0.4, 1.5);
  } else if (
      (act == GLFW_PRESS || act == GLFW_REPEAT) &&
      (key == GLFW_KEY_MINUS || key == GLFW_KEY_KP_SUBTRACT)) {
    ui->speed_scale = std::clamp(ui->speed_scale - 0.1, 0.4, 1.5);
  }
}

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
  lidar_n_elev_ = this->declare_parameter<int>("lidar_n_elev", 24);
  lidar_n_azim_ = this->declare_parameter<int>("lidar_n_azim", 180);
  lidar_cutoff_ = this->declare_parameter<double>("lidar_cutoff", 12.0);
  lidar_rate_hz_ = this->declare_parameter<double>("lidar_rate_hz", 15.0);
  use_viewer_ = this->declare_parameter<bool>("use_viewer", true);
  enable_viewer_teleop_ = this->declare_parameter<bool>("enable_viewer_teleop", true);
  enable_camera_ = this->declare_parameter<bool>("enable_camera", true);
  camera_name_ = this->declare_parameter<std::string>("camera_name", "head_cam");
  camera_width_ = this->declare_parameter<int>("camera_width", 640);
  camera_height_ = this->declare_parameter<int>("camera_height", 480);
  camera_rate_hz_ = this->declare_parameter<double>("camera_rate_hz", 50.0);

  init_mujoco();
  init_lidar_rays();

  // Reliable QoS so RViz2, ros2 topic echo, and SensorDataQoS subscribers all receive cleanly
  joint_state_pub_ = this->create_publisher<sensor_msgs::msg::JointState>("/joint_states", 10);
  odom_pub_ = this->create_publisher<nav_msgs::msg::Odometry>("/odom", 10);
  imu_pub_ = this->create_publisher<sensor_msgs::msg::Imu>("/imu", 10);
  lidar_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/lidar/points", 10);
  camera_image_pub_ = this->create_publisher<sensor_msgs::msg::Image>("/camera/image_raw", 10);
  camera_info_pub_ = this->create_publisher<sensor_msgs::msg::CameraInfo>("/camera/camera_info", 10);
  cmd_vel_pub_ = this->create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);

  joint_target_sub_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
      "/joint_targets",
      rclcpp::SensorDataQoS(),
      std::bind(&MujocoSimNode::on_joint_targets, this, std::placeholders::_1));

  tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
  static_tf_broadcaster_ = std::make_shared<tf2_ros::StaticTransformBroadcaster>(*this);
  publish_static_tf();

  state_timer_ = this->create_wall_timer(
      std::chrono::milliseconds(5),
      std::bind(&MujocoSimNode::publish_state, this));

  const auto lidar_period = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<double>(1.0 / std::max(lidar_rate_hz_, 1.0)));
  lidar_timer_ = this->create_wall_timer(
      lidar_period,
      std::bind(&MujocoSimNode::publish_lidar, this));

  last_cmd_time_ = std::chrono::steady_clock::now();
  running_.store(true);
  physics_thread_ = std::thread(&MujocoSimNode::physics_loop, this);
  const bool need_gl_thread = use_viewer_ || (enable_camera_ && head_cam_id_ >= 0);
  if (need_gl_thread) {
    viewer_thread_ = std::thread(&MujocoSimNode::viewer_loop, this);
  }

  RCLCPP_INFO(
      this->get_logger(),
      "Started mujoco_sim_node | xml=%s | dt=%.4fs (%.0f Hz) | nu=%d | lidar=%dx%d @ %.1f Hz | camera=%s",
      xml_path_.c_str(),
      m_->opt.timestep,
      1.0 / m_->opt.timestep,
      num_actuators_,
      lidar_n_elev_,
      lidar_n_azim_,
      lidar_rate_hz_,
      (enable_camera_ && head_cam_id_ >= 0)
          ? (camera_name_ + " " + std::to_string(camera_width_) + "x" +
             std::to_string(camera_height_) + " @ " +
             std::to_string(static_cast<int>(std::round(camera_rate_hz_))) + " Hz")
                .c_str()
          : "DISABLED");
}

MujocoSimNode::~MujocoSimNode() {
  running_.store(false);
  if (physics_thread_.joinable()) {
    physics_thread_.join();
  }
  if (viewer_thread_.joinable()) {
    viewer_thread_.join();
  }
  if (d_vis_) {
    mj_deleteData(d_vis_);
    d_vis_ = nullptr;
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
  d_vis_ = mj_makeData(m_);
  if (!d_ || !d_lidar_ || !d_vis_) {
    throw std::runtime_error("mj_makeData failed");
  }

  base_body_id_ = mj_name2id(m_, mjOBJ_BODY, "base");
  if (base_body_id_ < 0) {
    base_body_id_ = 1;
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

  head_cam_id_ = mj_name2id(m_, mjOBJ_CAMERA, camera_name_.c_str());
  if (enable_camera_ && head_cam_id_ < 0) {
    RCLCPP_WARN(
        this->get_logger(),
        "Camera '%s' not found; /camera/image_raw disabled.",
        camera_name_.c_str());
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
  std::vector<geometry_msgs::msg::TransformStamped> tfs;
  const auto stamp = this->get_clock()->now();

  if (lidar_site_id_ >= 0) {
    geometry_msgs::msg::TransformStamped tf_msg;
    tf_msg.header.stamp = stamp;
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
    tfs.push_back(tf_msg);
  }

  if (head_cam_id_ >= 0) {
    geometry_msgs::msg::TransformStamped cam_tf;
    cam_tf.header.stamp = stamp;
    cam_tf.header.frame_id = "base";
    cam_tf.child_frame_id = "head_cam_optical";

    const mjtNum* p = &m_->cam_pos[3 * head_cam_id_];
    const mjtNum* q = &m_->cam_quat[4 * head_cam_id_];  // MuJoCo [w, x, y, z]
    // MuJoCo camera looks along -Z with +Y up; ROS optical frame looks along +Z with +Y down
    const Eigen::Quaterniond q_mj(q[0], q[1], q[2], q[3]);
    const Eigen::Quaterniond q_mj_to_opt(0.0, 1.0, 0.0, 0.0);  // 180 deg about X
    const Eigen::Quaterniond q_opt = (q_mj * q_mj_to_opt).normalized();

    cam_tf.transform.translation.x = p[0];
    cam_tf.transform.translation.y = p[1];
    cam_tf.transform.translation.z = p[2];
    cam_tf.transform.rotation.w = q_opt.w();
    cam_tf.transform.rotation.x = q_opt.x();
    cam_tf.transform.rotation.y = q_opt.y();
    cam_tf.transform.rotation.z = q_opt.z();
    tfs.push_back(cam_tf);
  }

  if (!tfs.empty()) {
    static_tf_broadcaster_->sendTransform(tfs);
  }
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
  int trip_steps_left = 0;
  int trip_leg = 0;
  int next_trip_leg = 0;
  std::array<double, 3> trip_hold_q = {0.0, 0.0, 0.0};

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

    // Optional live stair-trip test perturbation (hotkey P in MuJoCo viewer)
    if (pending_trip_.exchange(0, std::memory_order_relaxed) > 0 &&
        num_actuators_ >= 12 && m_->nv >= 6) {
      trip_leg = next_trip_leg;
      next_trip_leg = (next_trip_leg + 1) % 4;
      for (int k = 0; k < 3; ++k) {
        const size_t idx = static_cast<size_t>(3 * trip_leg + k);
        trip_hold_q[static_cast<size_t>(k)] = d_->qpos[act_qpos_adr_[idx]];
      }
      // Pull HFE slightly back to simulate hooking a stair riser
      trip_hold_q[1] += (trip_leg < 2) ? -0.22 : 0.22;
      trip_steps_left = 75;  // 0.15 s at 500 Hz
      d_->qvel[3] += (trip_leg % 2 == 0) ? 1.2 : -1.2;  // Roll toward tripped leg
      d_->qvel[4] += 1.5;  // Forward nose-dive pitch impulse
      RCLCPP_WARN(
          this->get_logger(),
          "Applied live stair-trip to leg %d (0.15 s snag + pitch/roll kick)",
          trip_leg);
    }
    if (trip_steps_left > 0) {
      for (int k = 0; k < 3; ++k) {
        d_->ctrl[3 * trip_leg + k] = trip_hold_q[static_cast<size_t>(k)];
      }
      --trip_steps_left;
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

void MujocoSimNode::viewer_loop() {
  if (!glfwInit()) {
    RCLCPP_WARN(
        this->get_logger(),
        "glfwInit() failed; continuing headless without MuJoCo viewer/camera.");
    return;
  }

  const int win_w = use_viewer_ ? 1280 : std::max(camera_width_, 640);
  const int win_h = use_viewer_ ? 720 : std::max(camera_height_, 480);
  if (!use_viewer_) {
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
  }

  GLFWwindow* window =
      glfwCreateWindow(win_w, win_h, "Morpho-V2 MuJoCo Viewer (ROS 2)", nullptr, nullptr);
  if (!window) {
    RCLCPP_WARN(
        this->get_logger(),
        "glfwCreateWindow() failed; continuing headless without MuJoCo viewer/camera.");
    glfwTerminate();
    return;
  }

  glfwMakeContextCurrent(window);
  if (use_viewer_) {
    // Disable VSync so 60 Hz monitor refresh never quantizes a 50 Hz (20 ms) loop down to 30 Hz
    glfwSwapInterval(0);
  }

  mjvCamera cam;
  mjvCamera head_cam;
  mjvOption opt;
  mjvOption cam_opt;
  mjvScene scn;
  mjrContext con;

  reset_tracking_camera(&cam, base_body_id_);
  mjv_defaultCamera(&head_cam);
  head_cam.type = mjCAMERA_FIXED;
  head_cam.fixedcamid = head_cam_id_;
  mjv_defaultOption(&opt);
  mjv_defaultOption(&cam_opt);
  mjv_defaultScene(&scn);
  mjr_defaultContext(&con);
  mjv_makeScene(m_, &scn, 4000);
  mjr_makeContext(m_, &con, mjFONTSCALE_150);

  // Offscreen RGB camera buffers & exact pinhole CameraInfo
  const bool cam_active = enable_camera_ && head_cam_id_ >= 0 && con.offWidth > 0 && con.offHeight > 0;
  const int cam_w = cam_active ? std::min(camera_width_, con.offWidth) : 0;
  const int cam_h = cam_active ? std::min(camera_height_, con.offHeight) : 0;
  std::vector<unsigned char> rgb_raw;
  sensor_msgs::msg::Image img_msg;
  sensor_msgs::msg::CameraInfo info_msg;

  if (cam_active) {
    if (cam_w < camera_width_ || cam_h < camera_height_) {
      RCLCPP_WARN(
          this->get_logger(),
          "Clamping camera resolution to MuJoCo offscreen buffer %dx%d (requested %dx%d)",
          cam_w,
          cam_h,
          camera_width_,
          camera_height_);
    }
    const size_t row_bytes = static_cast<size_t>(cam_w) * 3;
    rgb_raw.resize(row_bytes * static_cast<size_t>(cam_h));

    img_msg.header.frame_id = "head_cam_optical";
    img_msg.width = static_cast<uint32_t>(cam_w);
    img_msg.height = static_cast<uint32_t>(cam_h);
    img_msg.encoding = "rgb8";
    img_msg.is_bigendian = false;
    img_msg.step = static_cast<uint32_t>(row_bytes);
    img_msg.data.resize(row_bytes * static_cast<size_t>(cam_h));

    const double fovy_deg = static_cast<double>(m_->cam_fovy[head_cam_id_]);
    const double fy = 0.5 * static_cast<double>(cam_h) / std::tan(0.5 * fovy_deg * kPi / 180.0);
    const double fx = fy;
    const double cx = 0.5 * static_cast<double>(cam_w);
    const double cy = 0.5 * static_cast<double>(cam_h);

    info_msg.header.frame_id = "head_cam_optical";
    info_msg.width = static_cast<uint32_t>(cam_w);
    info_msg.height = static_cast<uint32_t>(cam_h);
    info_msg.distortion_model = "plumb_bob";
    info_msg.d = {0.0, 0.0, 0.0, 0.0, 0.0};
    info_msg.k = {fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0};
    info_msg.r = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    info_msg.p = {fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0};
  }

  ViewerUiState ui;
  ui.m = m_;
  ui.cam = &cam;
  ui.base_body_id = base_body_id_;
  ui.teleop_enabled = enable_viewer_teleop_;
  ui.speed_scale = 1.0;
  ui.pending_trip = &pending_trip_;

  if (use_viewer_) {
    glfwSetWindowUserPointer(window, &ui);
    glfwSetMouseButtonCallback(window, mouse_button_cb);
    glfwSetCursorPosCallback(window, cursor_pos_cb);
    glfwSetScrollCallback(window, scroll_cb);
    glfwSetKeyCallback(window, key_cb);

    RCLCPP_INFO(
        this->get_logger(),
        "MuJoCo 3D Viewer ready | Hold-to-drive: WASD/Arrows=Move/Turn, Q/E=Strafe, "
        "Shift=Turbo, Ctrl=Slow, +/-=Speed, Space=Stop, P=Trip, T=Toggle teleop, R=Reset cam");
  } else {
    RCLCPP_INFO(this->get_logger(), "Headless offscreen camera GL context ready (%dx%d).", cam_w, cam_h);
  }

  const double loop_hz = std::clamp(camera_rate_hz_, 30.0, 60.0);
  const auto frame_dur = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(1.0 / loop_hz));
  const auto cam_period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(1.0 / std::max(camera_rate_hz_, 1.0)));
  const bool pub_every_frame = (camera_rate_hz_ >= loop_hz - 0.5);
  auto next_frame = std::chrono::steady_clock::now();
  auto last_cam_pub = next_frame - cam_period;
  bool teleop_was_active = false;

  while (running_.load(std::memory_order_relaxed) && (!use_viewer_ || !glfwWindowShouldClose(window))) {
    bool focused = false;
    bool fwd = false;
    bool back = false;
    bool turn_l = false;
    bool turn_r = false;
    bool strafe_l = false;
    bool strafe_r = false;
    bool stop_key = false;
    bool turbo = false;
    bool slow = false;
    bool any_drive_key = false;
    double vx = 0.0;
    double vy = 0.0;
    double vw = 0.0;

    if (use_viewer_) {
      glfwPollEvents();
      if (glfwWindowShouldClose(window)) {
        if (teleop_was_active) {
          cmd_vel_pub_->publish(geometry_msgs::msg::Twist{});
          teleop_was_active = false;
        }
        break;
      }

      // Sample simultaneous key states for hold-to-drive multi-key-chord teleop
      focused = (glfwGetWindowAttrib(window, GLFW_FOCUSED) == GLFW_TRUE);
      fwd =
          (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) ||
          (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS);
      back =
          (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) ||
          (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS);
      turn_l =
          (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) ||
          (glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS);
      turn_r =
          (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) ||
          (glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS);
      strafe_l = (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS);
      strafe_r = (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS);
      stop_key = (glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS);
      turbo =
          (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) ||
          (glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS);
      slow =
          (glfwGetKey(window, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS) ||
          (glfwGetKey(window, GLFW_KEY_RIGHT_CONTROL) == GLFW_PRESS);

      any_drive_key =
          fwd || back || turn_l || turn_r || strafe_l || strafe_r || stop_key;

      if (ui.teleop_enabled && focused && any_drive_key) {
        if (!stop_key) {
          const double mode_mult = turbo ? 1.35 : (slow ? 0.55 : 1.0);
          const double mult = ui.speed_scale * mode_mult;
          vx = std::clamp(
              (fwd ? 0.60 * mult : 0.0) - (back ? 0.40 * mult : 0.0), -0.55, 0.90);
          vy = std::clamp(
              ((strafe_l ? 1.0 : 0.0) - (strafe_r ? 1.0 : 0.0)) * 0.35 * mult, -0.45, 0.45);
          vw = std::clamp(
              ((turn_l ? 1.0 : 0.0) - (turn_r ? 1.0 : 0.0)) * 0.70 * mult, -0.95, 0.95);
        }
        geometry_msgs::msg::Twist cmd_msg;
        cmd_msg.linear.x = vx;
        cmd_msg.linear.y = vy;
        cmd_msg.angular.z = vw;
        cmd_vel_pub_->publish(cmd_msg);
        teleop_was_active = true;
      } else if (teleop_was_active) {
        // Publish zero once on release, focus loss, or toggle-off so external /cmd_vel publishers aren't fought
        cmd_vel_pub_->publish(geometry_msgs::msg::Twist{});
        teleop_was_active = false;
      }
    }

    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      std::copy(state_snap_.qpos.begin(), state_snap_.qpos.end(), d_vis_->qpos);
    }
    mj_kinematics(m_, d_vis_);
    mj_comPos(m_, d_vis_);
    mj_camlight(m_, d_vis_);

    // 1. Offscreen onboard RGB camera render (same single GL-owning thread)
    const auto now_cam = std::chrono::steady_clock::now();
    if (cam_active && (pub_every_frame || (now_cam - last_cam_pub) >= cam_period)) {
      last_cam_pub = pub_every_frame ? now_cam : (last_cam_pub + cam_period);
      if (now_cam - last_cam_pub > cam_period) {
        last_cam_pub = now_cam;
      }
      const mjrRect cam_vp = {0, 0, cam_w, cam_h};
      mjr_setBuffer(mjFB_OFFSCREEN, &con);
      mjv_updateScene(m_, d_vis_, &cam_opt, nullptr, &head_cam, mjCAT_ALL, &scn);
      mjr_render(cam_vp, &scn, &con);
      mjr_readPixels(rgb_raw.data(), nullptr, cam_vp, &con);

      // OpenGL framebuffer origin is bottom-left; flip vertically to ROS top-left row order
      const size_t row_bytes = static_cast<size_t>(cam_w) * 3;
      for (int y = 0; y < cam_h; ++y) {
        const size_t src_row = static_cast<size_t>(cam_h - 1 - y);
        std::memcpy(
            img_msg.data.data() + static_cast<size_t>(y) * row_bytes,
            rgb_raw.data() + src_row * row_bytes,
            row_bytes);
      }

      const auto cam_stamp = this->get_clock()->now();
      img_msg.header.stamp = cam_stamp;
      info_msg.header.stamp = cam_stamp;
      camera_image_pub_->publish(img_msg);
      camera_info_pub_->publish(info_msg);
    }

    // 2. Interactive MuJoCo 3D viewer window render
    if (use_viewer_) {
      int fb_w = 0;
      int fb_h = 0;
      glfwGetFramebufferSize(window, &fb_w, &fb_h);
      const mjrRect viewport = {0, 0, fb_w, fb_h};

      mjr_setBuffer(mjFB_WINDOW, &con);
      mjv_updateScene(m_, d_vis_, &opt, nullptr, &cam, mjCAT_ALL, &scn);
      mjr_render(viewport, &scn, &con);

      // On-screen teleop HUD overlay
      std::string active_keys;
      auto append_key = [&active_keys](const char* label) {
        if (!active_keys.empty()) active_keys += '+';
        active_keys += label;
      };
      if (ui.teleop_enabled && focused && any_drive_key) {
        if (stop_key) {
          active_keys = "STOP";
        } else {
          if (fwd) append_key("W");
          if (back) append_key("S");
          if (turn_l) append_key("A");
          if (turn_r) append_key("D");
          if (strafe_l) append_key("Q");
          if (strafe_r) append_key("E");
          if (turbo) {
            append_key("SHIFT");
          } else if (slow) {
            append_key("CTRL");
          }
        }
      } else {
        active_keys = "IDLE";
      }

      const char* mode_str = turbo ? "TURBO" : (slow ? "SLOW" : "NORM");
      const char* teleop_str = !ui.teleop_enabled ? "OFF (T)" : (focused ? "ON" : "UNFOCUSED");
      const double base_z = (m_->nq >= 3) ? d_vis_->qpos[2] : 0.0;

      char overlay_left[512];
      char overlay_right[512];
      std::snprintf(
          overlay_left,
          sizeof(overlay_left),
          "Teleop\n"
          "Keys\n"
          "Cmd (vx, vy, vw)\n"
          "Speed\n"
          "Base Z\n"
          "Controls");
      std::snprintf(
          overlay_right,
          sizeof(overlay_right),
          "%s\n"
          "%s\n"
          "(%+.2f, %+.2f, %+.2f)\n"
          "%.1fx [%s] (+/-)\n"
          "%.2f m\n"
          "Hold WASD/Arrows, Q/E, Shift/Ctrl, Space, P=Trip, T, R",
          teleop_str,
          active_keys.c_str(),
          vx,
          vy,
          vw,
          ui.speed_scale,
          mode_str,
          base_z);
      mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, viewport, overlay_left, overlay_right, &con);

      glfwSwapBuffers(window);
    }

    next_frame += frame_dur;
    const auto now = std::chrono::steady_clock::now();
    if (now > next_frame + frame_dur) {
      next_frame = now;
    }
    std::this_thread::sleep_until(next_frame);
  }

  if (teleop_was_active) {
    cmd_vel_pub_->publish(geometry_msgs::msg::Twist{});
  }

  mjv_freeScene(&scn);
  mjr_freeContext(&con);
  glfwDestroyWindow(window);
  glfwTerminate();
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
