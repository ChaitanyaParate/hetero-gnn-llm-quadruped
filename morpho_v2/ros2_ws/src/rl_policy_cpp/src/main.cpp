#include <memory>

#include "rclcpp/rclcpp.hpp"
#include "rl_policy_cpp/rl_policy_node.hpp"

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<rl_policy::RlPolicyNode>());
  rclcpp::shutdown();
  return 0;
}
