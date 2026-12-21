cmake_minimum_required(VERSION 3.16)
project(mujoco_sim_cpp)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(GLFW3 REQUIRED glfw3)
find_package(OpenGL REQUIRED)

# Locate MuJoCo 4.1.0 C headers & shared library inside the project .venv
set(MORPHO_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../..")
set(MUJOCO_DIR "${MORPHO_REPO_ROOT}/.venv/lib/python3.12/site-packages/mujoco")
set(MUJOCO_INCLUDE_DIR "${MUJOCO_DIR}/include")
set(MUJOCO_LIB "${MUJOCO_DIR}/libmujoco.so.4.1.0")

add_executable(mujoco_sim_node
  src/mujoco_sim_node.cpp
  src/main.cpp
)

target_include_directories(mujoco_sim_node PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${MUJOCO_INCLUDE_DIR}
  ${GLFW3_INCLUDE_DIRS}
)

target_compile_definitions(mujoco_sim_node PRIVATE
  MORPHO_REPO_ROOT="${MORPHO_REPO_ROOT}"
)

ament_target_dependencies(mujoco_sim_node
  rclcpp
  sensor_msgs
  nav_msgs
  geometry_msgs
  std_msgs
  tf2
  tf2_ros
)

target_link_libraries(mujoco_sim_node
  ${MUJOCO_LIB}
  Eigen3::Eigen
  Threads::Threads
  ${GLFW3_LIBRARIES}
  OpenGL::GL
)

set_target_properties(mujoco_sim_node PROPERTIES
  BUILD_RPATH "${MUJOCO_DIR}"
  INSTALL_RPATH "${MUJOCO_DIR}"
)

install(TARGETS mujoco_sim_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
