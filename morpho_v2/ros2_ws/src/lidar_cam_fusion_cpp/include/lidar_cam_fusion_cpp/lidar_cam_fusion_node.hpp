#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <memory>
#include <string>
#include <vector>

#include "geometry_msgs/msg/transform_stamped.hpp"
#include "lidar_cam_fusion_cpp/lidar_cam_fuser.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "std_msgs/msg/string.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"
#include "vision_msgs/msg/detection2_d_array.hpp"
#include "vision_msgs/msg/detection3_d_array.hpp"
#include "visualization_msgs/msg/marker_array.hpp"

namespace lidar_cam_fusion {

class LidarCamFusionNode : public rclcpp::Node {
 public:
  LidarCamFusionNode();

 private:
  void on_camera_info(const sensor_msgs::msg::CameraInfo::SharedPtr msg);
  void on_lidar(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
  void on_detections(const vision_msgs::msg::Detection2DArray::SharedPtr msg);

  bool lookup_isometry(const std::string& target_frame,
                       const std::string& source_frame,
                       const rclcpp::Time& stamp,
                       Eigen::Isometry3d& out_T) const;

  LidarCamFuser fuser_;

  std::string world_frame_ = "odom";
  std::string base_frame_ = "base";
  std::string camera_frame_ = "head_cam_optical";
  std::string lidar_frame_ = "lidar_link";

  CameraIntrinsics cam_;
  std::vector<Eigen::Vector3d> latest_lidar_pts_;
  std::string latest_lidar_frame_;

  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr cam_info_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_sub_;
  rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr det2d_sub_;

  rclcpp::Publisher<vision_msgs::msg::Detection3DArray>::SharedPtr det3d_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr scene_json_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
};

}  // namespace lidar_cam_fusion
