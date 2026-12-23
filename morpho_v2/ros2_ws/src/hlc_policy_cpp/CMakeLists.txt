cmake_minimum_required(VERSION 3.16)
project(hlc_policy_cpp)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(onnxruntime_vendor REQUIRED)

set(MORPHO_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../..")

add_library(hlc_onnx_runner SHARED
  src/hlc_onnx_runner.cpp
)
target_include_directories(hlc_onnx_runner PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(hlc_onnx_runner PUBLIC
  onnxruntime::onnxruntime
  Eigen3::Eigen
)

add_executable(hlc_policy_node
  src/hlc_policy_node.cpp
  src/main.cpp
)
target_include_directories(hlc_policy_node PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_definitions(hlc_policy_node PRIVATE
  MORPHO_REPO_ROOT="${MORPHO_REPO_ROOT}"
)
ament_target_dependencies(hlc_policy_node
  rclcpp
  sensor_msgs
  nav_msgs
  geometry_msgs
  std_msgs
  visualization_msgs
  tf2
  tf2_ros
)
target_link_libraries(hlc_policy_node
  hlc_onnx_runner
  Eigen3::Eigen
)

install(DIRECTORY include/
  DESTINATION include
)
install(TARGETS hlc_onnx_runner
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(TARGETS hlc_policy_node
  DESTINATION lib/${PROJECT_NAME}
)

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(onnxruntime_vendor Eigen3)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_hlc_policy test/test_hlc_policy.cpp)
  target_link_libraries(test_hlc_policy hlc_onnx_runner)
  target_compile_definitions(test_hlc_policy PRIVATE
    MORPHO_REPO_ROOT="${MORPHO_REPO_ROOT}"
  )
endif()

ament_package()
