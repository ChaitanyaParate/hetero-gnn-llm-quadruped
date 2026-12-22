#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace vision_yolo {

struct ColorShapeConfig {
  int min_area_px = 250;
  float mask_alpha = 0.35f;
};

struct SegmentedObject {
  std::string color;
  std::string shape;
  std::string label;
  float score = 0.90f;
  float x1 = 0.0f;
  float y1 = 0.0f;
  float x2 = 0.0f;
  float y2 = 0.0f;
  double area_px = 0.0;
  cv::Scalar vis_rgb;
  std::vector<cv::Point> contour;
};

class ColorShapeSegmenter {
 public:
  explicit ColorShapeSegmenter(const ColorShapeConfig& cfg = ColorShapeConfig{});

  std::vector<SegmentedObject> segment_rgb(const cv::Mat& rgb_img) const;

  void draw_segmentation_rgb(cv::Mat& rgb_img,
                             const std::vector<SegmentedObject>& objs,
                             double proc_ms) const;

  const ColorShapeConfig& config() const { return cfg_; }

 private:
  ColorShapeConfig cfg_;
  cv::Mat morph_kernel_;
};

}  // namespace vision_yolo
