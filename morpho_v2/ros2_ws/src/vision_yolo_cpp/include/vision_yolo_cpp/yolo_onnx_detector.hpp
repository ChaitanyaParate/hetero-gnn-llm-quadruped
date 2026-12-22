#pragma once

#include <onnxruntime_cxx_api.h>

#include <array>
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace vision_yolo {

struct YoloConfig {
  int input_width = 640;
  int input_height = 640;
  float conf_threshold = 0.25f;
  float iou_threshold = 0.45f;
  int intra_op_threads = 2;
};

struct Detection2DResult {
  int class_id = -1;
  std::string label;
  float score = 0.0f;
  float x1 = 0.0f;
  float y1 = 0.0f;
  float x2 = 0.0f;
  float y2 = 0.0f;
};

struct LetterboxTransform {
  float scale = 1.0f;
  int pad_x = 0;
  int pad_y = 0;
};

const std::array<const char*, 80>& coco_class_names();

LetterboxTransform letterbox_rgb(const cv::Mat& src_rgb,
                                 cv::Mat& dst_rgb,
                                 int dst_w,
                                 int dst_h);

std::vector<Detection2DResult> decode_yolov8_output(const float* data,
                                                    int dim1,
                                                    int dim2,
                                                    int orig_w,
                                                    int orig_h,
                                                    const LetterboxTransform& lb,
                                                    float conf_thresh,
                                                    float iou_thresh);

void draw_detections_rgb(cv::Mat& rgb_img,
                         const std::vector<Detection2DResult>& dets,
                         double infer_ms);

class YoloOnnxDetector {
 public:
  explicit YoloOnnxDetector(const std::string& onnx_path,
                            const YoloConfig& cfg = YoloConfig{});

  std::vector<Detection2DResult> detect_rgb(const cv::Mat& rgb_img);
  const YoloConfig& config() const { return cfg_; }

 private:
  YoloConfig cfg_;
  Ort::Env env_;
  Ort::MemoryInfo mem_info_;
  std::unique_ptr<Ort::Session> session_;
  std::string input_name_;
  std::string output_name_;
  cv::Mat letterbox_buf_;
  std::vector<float> input_tensor_;
};

}  // namespace vision_yolo
