#include <memory>

#include "rclcpp/rclcpp.hpp"
#include "vision_yolo_cpp/vision_yolo_node.hpp"

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<vision_yolo::VisionYoloNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
