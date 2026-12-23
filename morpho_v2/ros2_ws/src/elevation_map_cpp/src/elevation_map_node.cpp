#include "elevation_map_cpp/elevation_map_node.hpp"

#include <Eigen/Geometry>
#include <chrono>
#include <cmath>
#include <cstring>

#include "geometry_msgs/msg/transform_stamped.hpp"
#include "sensor_msgs/msg/point_field.hpp"
#include "std_msgs/msg/multi_array_dimension.hpp"
#include "tf2/exceptions.h"

namespace elevation_map {

ElevationMapNode::ElevationMapNode()
    : Node("elevation_map_node"),
      map_(this->declare_parameter<int>("grid_size", 47),
           static_cast<float>(this->declare_parameter<double>("resolution", 0.15)),
           this->declare_parameter<int>("fine_factor", 3)) {
  odom_frame_ = this->declare_parameter<std::string>("odom_frame", "odom");
  scan_cfg_.nominal_base_z =
      static_cast<float>(this->declare_parameter<double>("nominal_base_z", 0.53));
  const double scan_rate_hz = this->declare_parameter<double>("heightscan_rate_hz", 50.0);

  tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

  odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
      "/odom",
      rclcpp::SensorDataQoS(),
      std::bind(&ElevationMapNode::on_odom, this, std::placeholders::_1));

  lidar_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
      "/lidar/points",
      rclcpp::SensorDataQoS(),
      std::bind(&ElevationMapNode::on_lidar, this, std::placeholders::_1));

  heightscan_pub_ =
      this->create_publisher<std_msgs::msg::Float32MultiArray>("/elevation_map/heightscan", 10);
  ego_grid_pub_ =
      this->create_publisher<std_msgs::msg::Float32MultiArray>("/elevation_map/ego_grid", 10);
  trav_pub_ =
      this->create_publisher<nav_msgs::msg::OccupancyGrid>("/elevation_map/traversability", 10);
  grid_cloud_pub_ =
      this->create_publisher<sensor_msgs::msg::PointCloud2>("/elevation_map/grid_cloud", 10);

  const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<double>(1.0 / std::max(scan_rate_hz, 1.0)));
  heightscan_timer_ = this->create_wall_timer(
      period,
      std::bind(&ElevationMapNode::publish_heightscan, this));

  RCLCPP_INFO(
      this->get_logger(),
      "Started elevation_map_node | coarse=%dx%d (%.2f m) | fine=%dx%d (%.3f m) | scan=%.0f Hz",
      map_.grid_size(),
      map_.grid_size(),
      static_cast<double>(map_.resolution()),
      map_.fine_size(),
      map_.fine_size(),
      static_cast<double>(map_.resolution() / 3.0f),
      scan_rate_hz);
}

void ElevationMapNode::on_odom(const nav_msgs::msg::Odometry::SharedPtr msg) {
  const auto& p = msg->pose.pose.position;
  const auto& q = msg->pose.pose.orientation;
  robot_x_ = static_cast<float>(p.x);
  robot_y_ = static_cast<float>(p.y);
  robot_z_ = static_cast<float>(p.z);

  // Extract yaw from quaternion [w, x, y, z]
  const double siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
  const double cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
  robot_yaw_ = static_cast<float>(std::atan2(siny_cosp, cosy_cosp));
  has_odom_ = true;
}

void ElevationMapNode::on_lidar(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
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
      tf = tf_buffer_->lookupTransform(odom_frame_, msg->header.frame_id, tf2::TimePointZero);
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
  world_points_buf_.clear();
  world_points_buf_.reserve(num_pts);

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
    world_points_buf_.emplace_back(
        static_cast<float>(pw.x()),
        static_cast<float>(pw.y()),
        static_cast<float>(pw.z()));
  }

  map_.update_points(world_points_buf_, robot_x_, robot_y_, robot_z_);
  publish_traversability_and_cloud(msg->header.stamp);
}

void ElevationMapNode::publish_heightscan() {
  if (!has_odom_ || !map_.initialized()) {
    return;
  }
  std_msgs::msg::Float32MultiArray msg;
  msg.data = map_.extract_heightscan(robot_x_, robot_y_, robot_z_, robot_yaw_, scan_cfg_);
  heightscan_pub_->publish(msg);

  // Publish yaw-aligned NCHW [3, 33, 33] ego grid at half rate (25 Hz) for hlc_policy_cpp
  if ((heightscan_tick_++ % 2) == 0) {
    std_msgs::msg::Float32MultiArray ego_msg;
    ego_msg.data = map_.extract_ego_grid(robot_x_, robot_y_, robot_z_, robot_yaw_, ego_cfg_);
    ego_msg.layout.dim.resize(3);
    const uint32_t sz = static_cast<uint32_t>(ego_cfg_.size);
    ego_msg.layout.dim[0].label = "channels";
    ego_msg.layout.dim[0].size = 3u;
    ego_msg.layout.dim[0].stride = 3u * sz * sz;
    ego_msg.layout.dim[1].label = "x";
    ego_msg.layout.dim[1].size = sz;
    ego_msg.layout.dim[1].stride = sz * sz;
    ego_msg.layout.dim[2].label = "y";
    ego_msg.layout.dim[2].size = sz;
    ego_msg.layout.dim[2].stride = sz;
    ego_grid_pub_->publish(ego_msg);
  }
}

void ElevationMapNode::publish_traversability_and_cloud(const rclcpp::Time& stamp) {
  const int g_sz = map_.grid_size();
  const int half = map_.half();
  const float res = map_.resolution();

  // 1. OccupancyGrid (data[gy * width + gx]: -1=Unknown, 0=Flat, 50=Stair, 100=Obstacle)
  nav_msgs::msg::OccupancyGrid grid;
  grid.header.stamp = stamp;
  grid.header.frame_id = odom_frame_;
  grid.info.resolution = res;
  grid.info.width = static_cast<uint32_t>(g_sz);
  grid.info.height = static_cast<uint32_t>(g_sz);
  grid.info.origin.position.x = static_cast<double>(map_.origin_ix() - half) * res;
  grid.info.origin.position.y = static_cast<double>(map_.origin_iy() - half) * res;
  grid.info.origin.position.z = static_cast<double>(map_.z_support());
  grid.info.origin.orientation.w = 1.0;

  grid.data.assign(static_cast<size_t>(g_sz * g_sz), -1);
  size_t valid_cells = 0;

  for (int gx = 0; gx < g_sz; ++gx) {
    for (int gy = 0; gy < g_sz; ++gy) {
      const float zv = map_.z_at(gx, gy);
      const CellClass cls = map_.class_at(gx, gy);
      const size_t ros_idx = static_cast<size_t>(gy * g_sz + gx);
      if (cls == CellClass::Flat) {
        grid.data[ros_idx] = 0;
      } else if (cls == CellClass::Stair) {
        grid.data[ros_idx] = 50;
      } else if (cls == CellClass::Obstacle) {
        grid.data[ros_idx] = 100;
      }
      if (std::isfinite(zv)) {
        ++valid_cells;
      }
    }
  }
  trav_pub_->publish(grid);

  // 2. Color-coded 3D elevation cloud (XYZRGB: Green=Flat, Orange=Stair, Red=Obstacle)
  sensor_msgs::msg::PointCloud2 cloud;
  cloud.header.stamp = stamp;
  cloud.header.frame_id = odom_frame_;
  cloud.height = 1;
  cloud.width = static_cast<uint32_t>(valid_cells);
  cloud.is_bigendian = false;
  cloud.is_dense = true;
  cloud.point_step = 16;  // x, y, z, rgb
  cloud.row_step = cloud.point_step * cloud.width;

  cloud.fields.resize(4);
  const char* names[4] = {"x", "y", "z", "rgb"};
  for (uint32_t f = 0; f < 4; ++f) {
    cloud.fields[f].name = names[f];
    cloud.fields[f].offset = f * 4;
    cloud.fields[f].datatype = sensor_msgs::msg::PointField::FLOAT32;
    cloud.fields[f].count = 1;
  }

  cloud.data.resize(static_cast<size_t>(cloud.row_step));
  uint8_t* ptr = cloud.data.data();

  for (int gx = 0; gx < g_sz; ++gx) {
    for (int gy = 0; gy < g_sz; ++gy) {
      const float zv = map_.z_at(gx, gy);
      if (!std::isfinite(zv)) {
        continue;
      }
      const Eigen::Vector2f wxy = map_.grid_to_world(gx, gy);
      const CellClass cls = map_.class_at(gx, gy);

      uint8_t r = 130;
      uint8_t g = 135;
      uint8_t b = 145;
      if (cls == CellClass::Flat) {
        r = 60; g = 210; b = 80;
      } else if (cls == CellClass::Stair) {
        r = 255; g = 155; b = 30;
      } else if (cls == CellClass::Obstacle) {
        r = 235; g = 55; b = 45;
      }
      const uint32_t rgb_packed =
          (static_cast<uint32_t>(r) << 16) |
          (static_cast<uint32_t>(g) << 8) |
          static_cast<uint32_t>(b);

      const float px = wxy.x();
      const float py = wxy.y();
      std::memcpy(ptr + 0, &px, sizeof(float));
      std::memcpy(ptr + 4, &py, sizeof(float));
      std::memcpy(ptr + 8, &zv, sizeof(float));
      std::memcpy(ptr + 12, &rgb_packed, sizeof(uint32_t));
      ptr += 16;
    }
  }
  grid_cloud_pub_->publish(cloud);
}

}  // namespace elevation_map
