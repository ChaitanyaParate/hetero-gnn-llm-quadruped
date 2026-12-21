#include <memory>

#include "mujoco_sim_cpp/mujoco_sim_node.hpp"
#include "rclcpp/rclcpp.hpp"

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<mujoco_sim::MujocoSimNode>());
  rclcpp::shutdown();
  return 0;
}
