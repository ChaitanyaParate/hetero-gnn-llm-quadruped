#include "vision_yolo_cpp/vision_yolo_node.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <opencv2/imgproc.hpp>

namespace vision_yolo {

VisionYoloNode::VisionYoloNode() : Node("vision_yolo_node") {
  const std::string default_onnx =
      std::string(MORPHO_REPO_ROOT) + "/morpho_v2/exported/yolov8n.onnx";

  const std::string onnx_path = this->declare_parameter<std::string>("onnx_path", default_onnx);
  const std::string image_topic =
      this->declare_parameter<std::string>("image_topic", "/camera/image_raw");

  enable_color_shape_ = this->declare_parameter<bool>("enable_color_shape", true);
  enable_yolo_ = this->declare_parameter<bool>("enable_yolo", true);
  publish_debug_image_ = this->declare_parameter<bool>("publish_debug_image", true);

  ColorShapeConfig seg_cfg;
  seg_cfg.min_area_px = this->declare_parameter<int>("min_segment_area_px", 250);
  seg_cfg.mask_alpha = 0.35f;
  segmenter_ = ColorShapeSegmenter(seg_cfg);

  YoloConfig cfg;
  cfg.conf_threshold = static_cast<float>(this->declare_parameter<double>("conf_threshold", 0.25));
  cfg.iou_threshold = static_cast<float>(this->declare_parameter<double>("iou_threshold", 0.45));
  cfg.intra_op_threads = this->declare_parameter<int>("intra_op_threads", 4);

  if (enable_yolo_) {
    try {
      detector_ = std::make_unique<YoloOnnxDetector>(onnx_path, cfg);
    } catch (const std::exception& e) {
      RCLCPP_WARN(
          this->get_logger(),
          "YOLO disabled (continuing with 50 Hz color+shape segmentation): %s",
          e.what());
      enable_yolo_ = false;
    }
  }

  // keep_last(1) guarantees we always process the newest camera frame with zero lag
  image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
      image_topic,
      rclcpp::SensorDataQoS().keep_last(1),
      std::bind(&VisionYoloNode::on_image, this, std::placeholders::_1));

  det_pub_ = this->create_publisher<vision_msgs::msg::Detection2DArray>("/detections_2d", 10);
  if (enable_color_shape_) {
    seg_img_pub_ = this->create_publisher<sensor_msgs::msg::Image>("/camera/segmented", 10);
  }
  if (publish_debug_image_) {
    debug_img_pub_ = this->create_publisher<sensor_msgs::msg::Image>("/camera/yolo_debug", 10);
  }

  if (enable_yolo_ && detector_) {
    yolo_thread_ = std::thread(&VisionYoloNode::yolo_worker_loop, this);
  }

  RCLCPP_INFO(
      this->get_logger(),
      "Started vision_yolo_node | topic=%s | color_shape=%s (min_area=%d) | async_yolo=%s | threads=%d",
      image_topic.c_str(),
      enable_color_shape_ ? "ON" : "OFF",
      seg_cfg.min_area_px,
      (enable_yolo_ && detector_) ? "ON" : "OFF",
      cfg.intra_op_threads);
}

VisionYoloNode::~VisionYoloNode() {
  running_.store(false);
  yolo_cv_.notify_all();
  if (yolo_thread_.joinable()) {
    yolo_thread_.join();
  }
}

void VisionYoloNode::yolo_worker_loop() {
  while (running_.load()) {
    cv::Mat frame_rgb;
    {
      std::unique_lock<std::mutex> lock(yolo_in_mutex_);
      yolo_cv_.wait(lock, [this]() { return !running_.load() || has_new_frame_; });
      if (!running_.load()) {
        break;
      }
      frame_rgb = std::move(latest_rgb_);
      has_new_frame_ = false;
    }

    if (frame_rgb.empty() || !detector_) {
      continue;
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto dets = detector_->detect_rgb(frame_rgb);
    const double infer_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    {
      std::lock_guard<std::mutex> lock(yolo_out_mutex_);
      cached_yolo_dets_ = std::move(dets);
      cached_yolo_ms_ = infer_ms;
    }
  }
}

void VisionYoloNode::publish_rgb_image(
    const rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr& pub,
    const std_msgs::msg::Header& header,
    const cv::Mat& rgb_img) const {
  if (!pub || rgb_img.empty()) {
    return;
  }
  sensor_msgs::msg::Image out;
  out.header = header;
  out.width = static_cast<uint32_t>(rgb_img.cols);
  out.height = static_cast<uint32_t>(rgb_img.rows);
  out.encoding = "rgb8";
  out.is_bigendian = false;
  out.step = static_cast<uint32_t>(rgb_img.cols * 3);
  const size_t total_bytes = static_cast<size_t>(out.step) * static_cast<size_t>(out.height);
  out.data.resize(total_bytes);
  if (rgb_img.isContinuous()) {
    std::memcpy(out.data.data(), rgb_img.data, total_bytes);
  } else {
    for (int y = 0; y < rgb_img.rows; ++y) {
      std::memcpy(
          out.data.data() + static_cast<size_t>(y) * out.step,
          rgb_img.ptr<uint8_t>(y),
          out.step);
    }
  }
  pub->publish(out);
}

void VisionYoloNode::on_image(const sensor_msgs::msg::Image::SharedPtr msg) {
  if (msg->width == 0 || msg->height == 0 || msg->data.empty()) {
    return;
  }

  cv::Mat rgb_img;
  if (msg->encoding == "rgb8") {
    rgb_img = cv::Mat(
        static_cast<int>(msg->height),
        static_cast<int>(msg->width),
        CV_8UC3,
        const_cast<uint8_t*>(msg->data.data()),
        static_cast<size_t>(msg->step));
  } else if (msg->encoding == "bgr8") {
    cv::Mat bgr(
        static_cast<int>(msg->height),
        static_cast<int>(msg->width),
        CV_8UC3,
        const_cast<uint8_t*>(msg->data.data()),
        static_cast<size_t>(msg->step));
    cv::cvtColor(bgr, rgb_img, cv::COLOR_BGR2RGB);
  } else {
    RCLCPP_WARN_THROTTLE(
        this->get_logger(),
        *this->get_clock(),
        3000,
        "Unsupported image encoding '%s' (expected rgb8 or bgr8)",
        msg->encoding.c_str());
    return;
  }

  // Non-blocking handoff to async YOLO worker (drops stale intermediate frames cleanly)
  if (enable_yolo_ && detector_) {
    std::lock_guard<std::mutex> lock(yolo_in_mutex_);
    latest_rgb_ = rgb_img.clone();
    has_new_frame_ = true;
    yolo_cv_.notify_one();
  }

  // Fast (~1.5-2.5 ms) color + shape segmentation inline at full 50 Hz
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<SegmentedObject> seg_objs;
  if (enable_color_shape_) {
    seg_objs = segmenter_.segment_rgb(rgb_img);
  }
  const double seg_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  std::vector<Detection2DResult> yolo_dets;
  double yolo_ms = 0.0;
  if (enable_yolo_ && detector_) {
    std::lock_guard<std::mutex> lock(yolo_out_mutex_);
    yolo_dets = cached_yolo_dets_;
    yolo_ms = cached_yolo_ms_;
  }

  // Publish merged /detections_2d (color+shape segmented objects + latest YOLO detections)
  vision_msgs::msg::Detection2DArray out_msg;
  out_msg.header = msg->header;
  out_msg.detections.reserve(seg_objs.size() + yolo_dets.size());

  auto push_det = [&out_msg, &msg](const std::string& label,
                                   float score,
                                   float x1,
                                   float y1,
                                   float x2,
                                   float y2) {
    vision_msgs::msg::Detection2D d;
    d.header = msg->header;
    d.id = label;
    d.bbox.center.position.x = 0.5 * static_cast<double>(x1 + x2);
    d.bbox.center.position.y = 0.5 * static_cast<double>(y1 + y2);
    d.bbox.center.theta = 0.0;
    d.bbox.size_x = static_cast<double>(x2 - x1);
    d.bbox.size_y = static_cast<double>(y2 - y1);

    vision_msgs::msg::ObjectHypothesisWithPose hyp;
    hyp.hypothesis.class_id = label;
    hyp.hypothesis.score = static_cast<double>(score);
    d.results.push_back(hyp);
    out_msg.detections.push_back(std::move(d));
  };

  for (const auto& obj : seg_objs) {
    push_det(obj.label, obj.score, obj.x1, obj.y1, obj.x2, obj.y2);
  }
  for (const auto& det : yolo_dets) {
    push_det(det.label, det.score, det.x1, det.y1, det.x2, det.y2);
  }
  det_pub_->publish(out_msg);

  // Publish pure translucent color+shape segmentation view
  if (enable_color_shape_ && seg_img_pub_) {
    cv::Mat seg_vis = rgb_img.clone();
    segmenter_.draw_segmentation_rgb(seg_vis, seg_objs, seg_ms);
    publish_rgb_image(seg_img_pub_, msg->header, seg_vis);
  }

  // Publish combined view (/camera/yolo_debug): color+shape masks + async YOLO boxes
  if (publish_debug_image_ && debug_img_pub_) {
    cv::Mat dbg_vis = rgb_img.clone();
    if (enable_color_shape_) {
      segmenter_.draw_segmentation_rgb(dbg_vis, seg_objs, seg_ms);
    }
    if (enable_yolo_ && detector_) {
      draw_detections_rgb(dbg_vis, yolo_dets, yolo_ms);
    }
    publish_rgb_image(debug_img_pub_, msg->header, dbg_vis);
  }

  accum_seg_ms_ += seg_ms;
  ++frame_count_;
  RCLCPP_INFO_THROTTLE(
      this->get_logger(),
      *this->get_clock(),
      3000,
      "Vision 50Hz | seg=%.1f ms (%zu objs) | yolo=%.1f ms (%zu objs)",
      accum_seg_ms_ / std::max(frame_count_, 1),
      seg_objs.size(),
      yolo_ms,
      yolo_dets.size());
}

}  // namespace vision_yolo
