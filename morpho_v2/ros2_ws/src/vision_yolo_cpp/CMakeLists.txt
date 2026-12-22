cmake_minimum_required(VERSION 3.16)
project(vision_yolo_cpp)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(onnxruntime_vendor REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)

set(MORPHO_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../..")

add_library(yolo_onnx_detector SHARED
  src/yolo_onnx_detector.cpp
  src/color_shape_segmenter.cpp
)
target_include_directories(yolo_onnx_detector PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(yolo_onnx_detector PUBLIC
  onnxruntime::onnxruntime
  ${OpenCV_LIBS}
)

add_executable(vision_yolo_node
  src/vision_yolo_node.cpp
  src/main.cpp
)
target_include_directories(vision_yolo_node PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_definitions(vision_yolo_node PRIVATE
  MORPHO_REPO_ROOT="${MORPHO_REPO_ROOT}"
)
ament_target_dependencies(vision_yolo_node
  rclcpp
  sensor_msgs
  vision_msgs
)
target_link_libraries(vision_yolo_node
  yolo_onnx_detector
)

install(DIRECTORY include/
  DESTINATION include
)
install(TARGETS yolo_onnx_detector
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(TARGETS vision_yolo_node
  DESTINATION lib/${PROJECT_NAME}
)

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(onnxruntime_vendor OpenCV)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_yolo_detector test/test_yolo_detector.cpp)
  target_link_libraries(test_yolo_detector yolo_onnx_detector)
  target_compile_definitions(test_yolo_detector PRIVATE
    MORPHO_REPO_ROOT="${MORPHO_REPO_ROOT}"
  )
endif()

ament_package()
