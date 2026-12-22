#include <memory>

#include "lidar_cam_fusion_cpp/lidar_cam_fusion_node.hpp"
#include "rclcpp/rclcpp.hpp"

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<lidar_cam_fusion::LidarCamFusionNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
