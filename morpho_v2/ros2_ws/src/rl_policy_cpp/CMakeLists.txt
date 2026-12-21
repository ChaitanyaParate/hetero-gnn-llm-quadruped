cmake_minimum_required(VERSION 3.16)
project(rl_policy_cpp)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(morpho_graph_cpp REQUIRED)
find_package(onnxruntime_vendor REQUIRED)

set(MORPHO_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../..")

add_library(onnx_policy_runner SHARED
  src/onnx_policy_runner.cpp
)
target_include_directories(onnx_policy_runner PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(onnx_policy_runner PUBLIC
  morpho_graph_cpp::morpho_graph_cpp
  onnxruntime::onnxruntime
  Eigen3::Eigen
)

add_executable(rl_policy_node
  src/rl_policy_node.cpp
  src/main.cpp
)
target_include_directories(rl_policy_node PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_definitions(rl_policy_node PRIVATE
  MORPHO_REPO_ROOT="${MORPHO_REPO_ROOT}"
)
ament_target_dependencies(rl_policy_node
  rclcpp
  sensor_msgs
  geometry_msgs
  std_msgs
)
target_link_libraries(rl_policy_node
  onnx_policy_runner
)

install(DIRECTORY include/
  DESTINATION include
)
install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)
install(TARGETS onnx_policy_runner
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(TARGETS rl_policy_node
  DESTINATION lib/${PROJECT_NAME}
)

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(morpho_graph_cpp onnxruntime_vendor Eigen3)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_rl_policy test/test_rl_policy.cpp)
  target_link_libraries(test_rl_policy onnx_policy_runner)
  target_compile_definitions(test_rl_policy PRIVATE
    MORPHO_REPO_ROOT="${MORPHO_REPO_ROOT}"
  )
endif()

ament_package()
