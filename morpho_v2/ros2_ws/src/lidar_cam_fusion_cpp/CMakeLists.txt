cmake_minimum_required(VERSION 3.16)
project(lidar_cam_fusion_cpp)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(Eigen3 REQUIRED)

add_library(lidar_cam_fuser SHARED
  src/lidar_cam_fuser.cpp
)
target_include_directories(lidar_cam_fuser PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(lidar_cam_fuser PUBLIC
  Eigen3::Eigen
)

add_executable(lidar_cam_fusion_node
  src/lidar_cam_fusion_node.cpp
  src/main.cpp
)
target_include_directories(lidar_cam_fusion_node PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
ament_target_dependencies(lidar_cam_fusion_node
  rclcpp
  sensor_msgs
  vision_msgs
  visualization_msgs
  geometry_msgs
  std_msgs
  tf2
  tf2_ros
)
target_link_libraries(lidar_cam_fusion_node
  lidar_cam_fuser
  Eigen3::Eigen
)

install(DIRECTORY include/
  DESTINATION include
)
install(TARGETS lidar_cam_fuser
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(TARGETS lidar_cam_fusion_node
  DESTINATION lib/${PROJECT_NAME}
)

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(Eigen3)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_lidar_cam_fuser test/test_lidar_cam_fuser.cpp)
  target_link_libraries(test_lidar_cam_fuser lidar_cam_fuser)
endif()

ament_package()
