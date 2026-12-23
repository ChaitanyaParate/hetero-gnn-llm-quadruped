#pragma once

#include <Eigen/Core>
#include <memory>
#include <string>
#include <vector>

#include "elevation_map_cpp/rolling_elevation_map.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"

namespace elevation_map {

class ElevationMapNode : public rclcpp::Node {
 public:
  ElevationMapNode();

 private:
  void on_odom(const nav_msgs::msg::Odometry::SharedPtr msg);
  void on_lidar(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
  void publish_heightscan();
  void publish_traversability_and_cloud(const rclcpp::Time& stamp);

  RollingElevationMap map_;
  ScanConfig scan_cfg_;
  EgoGridConfig ego_cfg_;

  std::string odom_frame_ = "odom";
  bool has_odom_ = false;
  int heightscan_tick_ = 0;
  float robot_x_ = 0.0f;
  float robot_y_ = 0.0f;
  float robot_z_ = 0.56f;
  float robot_yaw_ = 0.0f;

  std::vector<Eigen::Vector3f> world_points_buf_;

  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_sub_;

  rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr heightscan_pub_;
  rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr ego_grid_pub_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr trav_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr grid_cloud_pub_;

  rclcpp::TimerBase::SharedPtr heightscan_timer_;
};

}  // namespace elevation_map
