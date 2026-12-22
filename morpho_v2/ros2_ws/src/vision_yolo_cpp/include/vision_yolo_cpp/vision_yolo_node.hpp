#pragma once

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <opencv2/core.hpp>
#include <string>
#include <thread>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "vision_msgs/msg/detection2_d_array.hpp"
#include "vision_yolo_cpp/color_shape_segmenter.hpp"
#include "vision_yolo_cpp/yolo_onnx_detector.hpp"

namespace vision_yolo {

class VisionYoloNode : public rclcpp::Node {
 public:
  VisionYoloNode();
  ~VisionYoloNode() override;

  VisionYoloNode(const VisionYoloNode&) = delete;
  VisionYoloNode& operator=(const VisionYoloNode&) = delete;

 private:
  void on_image(const sensor_msgs::msg::Image::SharedPtr msg);
  void yolo_worker_loop();
  void publish_rgb_image(const rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr& pub,
                         const std_msgs::msg::Header& header,
                         const cv::Mat& rgb_img) const;

  std::unique_ptr<YoloOnnxDetector> detector_;
  ColorShapeSegmenter segmenter_;

  bool enable_color_shape_ = true;
  bool enable_yolo_ = true;
  bool publish_debug_image_ = true;

  // Async YOLO worker state (keeps 50 Hz color+shape segmentation non-blocking)
  std::atomic<bool> running_{true};
  std::thread yolo_thread_;
  std::mutex yolo_in_mutex_;
  std::condition_variable yolo_cv_;
  cv::Mat latest_rgb_;
  bool has_new_frame_ = false;

  std::mutex yolo_out_mutex_;
  std::vector<Detection2DResult> cached_yolo_dets_;
  double cached_yolo_ms_ = 0.0;

  double accum_seg_ms_ = 0.0;
  int frame_count_ = 0;

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr det_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr seg_img_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_img_pub_;
};

}  // namespace vision_yolo
