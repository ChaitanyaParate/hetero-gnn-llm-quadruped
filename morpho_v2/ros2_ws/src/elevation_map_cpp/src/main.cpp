#include <memory>

#include "elevation_map_cpp/elevation_map_node.hpp"
#include "rclcpp/rclcpp.hpp"

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<elevation_map::ElevationMapNode>());
  rclcpp::shutdown();
  return 0;
}
