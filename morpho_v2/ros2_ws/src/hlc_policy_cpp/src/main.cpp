#include "hlc_policy_cpp/hlc_policy_node.hpp"

#include "rclcpp/rclcpp.hpp"

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<hlc_policy::HlcPolicyNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
