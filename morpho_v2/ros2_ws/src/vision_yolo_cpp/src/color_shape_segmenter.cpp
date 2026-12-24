#include "vision_yolo_cpp/color_shape_segmenter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <opencv2/imgproc.hpp>

namespace vision_yolo {

namespace {

constexpr double kPi = 3.14159265358979323846;

struct ColorSpec {
  const char* name;
  cv::Scalar vis_rgb;
};

std::string classify_shape(const std::vector<cv::Point>& contour,
                           double area,
                           const cv::Rect& bbox,
                           int img_cols,
                           int img_rows,
                           const std::string& color_name) {
  const double perimeter = cv::arcLength(contour, true);
  const double circularity =
      (perimeter > 1.0e-3) ? (4.0 * kPi * area / (perimeter * perimeter)) : 0.0;

  // Enclosing-circle fill cleanly separates spheres (~0.90-0.98) from squares (2/pi ~0.637)
  // and 3D perspective cube hexagons (~0.75-0.82)
  cv::Point2f center;
  float radius = 0.0f;
  cv::minEnclosingCircle(contour, center, radius);
  const double encl_area = kPi * static_cast<double>(radius) * static_cast<double>(radius);
  const double encl_fill = (encl_area > 1.0e-3) ? (area / encl_area) : 0.0;

  std::vector<cv::Point> hull;
  cv::convexHull(contour, hull);
  const double hull_area = cv::contourArea(hull);
  const double solidity = (hull_area > 1.0e-3) ? (area / hull_area) : 0.0;

  std::vector<cv::Point> approx;
  cv::approxPolyDP(contour, approx, 0.035 * perimeter, true);
  std::vector<cv::Point> approx_tight;
  cv::approxPolyDP(contour, approx_tight, 0.022 * perimeter, true);

  const float aspect =
      static_cast<float>(bbox.height) / static_cast<float>(std::max(bbox.width, 1));
  const double extent =
      area / static_cast<double>(std::max(bbox.width * bbox.height, 1));

  const bool touches_border =
      (bbox.x <= 2 || bbox.y <= 2 ||
       bbox.x + bbox.width >= img_cols - 2 ||
       bbox.y + bbox.height >= img_rows - 2);
  const bool full_sphere =
      (circularity >= 0.83 && encl_fill >= 0.85 && approx_tight.size() >= 7 &&
       aspect >= 0.75f && aspect <= 1.35f);
  const bool clipped_sphere =
      (touches_border && circularity >= 0.80 && encl_fill >= 0.74 && solidity >= 0.92 &&
       approx_tight.size() >= 6 && aspect >= 0.65f && aspect <= 1.50f);
  if (full_sphere || clipped_sphere) {
    return "sphere";
  }
  if (approx.size() == 3 || (color_name == "orange" && aspect >= 0.95f && extent < 0.78)) {
    return "cone";
  }
  if ((approx_tight.size() >= 4 && approx_tight.size() <= 6 && solidity >= 0.85) ||
      extent >= 0.65) {
    if (aspect >= 1.45f) {
      return "pillar";
    }
    if (aspect <= 0.68f) {
      return "wide_box";
    }
    return "box";
  }
  return "polygon";
}

std::string build_semantic_label(const std::string& color, const std::string& shape) {
  if (color == "green" && shape == "sphere") {
    return "green_sphere (plant)";
  }
  if (color == "blue" && (shape == "box" || shape == "pillar")) {
    return "blue_box (backpack)";
  }
  if (color == "orange" && (shape == "cone" || shape == "pillar" || shape == "box")) {
    return "orange_cone";
  }
  if (color == "brown") {
    return "brown_" + shape + " (wood)";
  }
  return color + "_" + shape;
}

}  // namespace

ColorShapeSegmenter::ColorShapeSegmenter(const ColorShapeConfig& cfg)
    : cfg_(cfg),
      morph_kernel_(cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5))) {}

std::vector<SegmentedObject> ColorShapeSegmenter::segment_rgb(const cv::Mat& rgb_img) const {
  if (rgb_img.empty() || rgb_img.channels() != 3) {
    return {};
  }

  cv::Mat hsv;
  cv::cvtColor(rgb_img, hsv, cv::COLOR_RGB2HSV);

  // Disjoint HSV masks tuned to MuJoCo demo_apartment.xml lighting (rejects low-sat walls/stairs)
  cv::Mat red_low, red_high, red_mask;
  cv::inRange(hsv, cv::Scalar(0, 120, 45), cv::Scalar(8, 255, 255), red_low);
  cv::inRange(hsv, cv::Scalar(170, 120, 45), cv::Scalar(179, 255, 255), red_high);
  cv::bitwise_or(red_low, red_high, red_mask);

  cv::Mat orange_mask;
  cv::inRange(hsv, cv::Scalar(9, 165, 150), cv::Scalar(22, 255, 255), orange_mask);

  cv::Mat yellow_mask;
  cv::inRange(hsv, cv::Scalar(23, 130, 120), cv::Scalar(36, 255, 255), yellow_mask);

  cv::Mat green_mask;
  cv::inRange(hsv, cv::Scalar(42, 105, 45), cv::Scalar(92, 255, 255), green_mask);

  cv::Mat blue_mask;
  cv::inRange(hsv, cv::Scalar(98, 155, 45), cv::Scalar(130, 255, 255), blue_mask);

  cv::Mat brown_mask, not_orange;
  cv::inRange(hsv, cv::Scalar(9, 100, 45), cv::Scalar(22, 175, 160), brown_mask);
  cv::bitwise_not(orange_mask, not_orange);
  cv::bitwise_and(brown_mask, not_orange, brown_mask);

  const std::vector<std::pair<ColorSpec, cv::Mat>> masks = {
      {{"red", cv::Scalar(235, 65, 65)}, red_mask},
      {{"orange", cv::Scalar(255, 145, 30)}, orange_mask},
      {{"yellow", cv::Scalar(240, 220, 50)}, yellow_mask},
      {{"green", cv::Scalar(55, 210, 95)}, green_mask},
      {{"blue", cv::Scalar(70, 140, 255)}, blue_mask},
      {{"brown", cv::Scalar(185, 130, 75)}, brown_mask},
  };

  std::vector<SegmentedObject> results;
  results.reserve(24);
  const double img_area = static_cast<double>(std::max(rgb_img.cols * rgb_img.rows, 1));

  for (const auto& [spec, raw_mask] : masks) {
    cv::Mat clean;
    cv::morphologyEx(raw_mask, clean, cv::MORPH_OPEN, morph_kernel_);
    cv::morphologyEx(clean, clean, cv::MORPH_CLOSE, morph_kernel_);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(clean, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    const std::string color_name(spec.name);
    for (auto& c : contours) {
      const double area = cv::contourArea(c);
      if (area < static_cast<double>(cfg_.min_area_px)) {
        continue;
      }

      const cv::Rect bbox = cv::boundingRect(c);
      // Reject wide skybox strips touching the very top edge
      if (color_name == "blue" && bbox.y <= 2 && bbox.width > static_cast<int>(rgb_img.cols * 0.45f)) {
        continue;
      }

      const std::string shape =
          classify_shape(c, area, bbox, rgb_img.cols, rgb_img.rows, color_name);
      const std::string label = build_semantic_label(color_name, shape);
      const double extent = area / static_cast<double>(std::max(bbox.width * bbox.height, 1));
      const float area_boost = static_cast<float>(std::min(area / (0.04 * img_area), 1.0));
      const float score = std::clamp(
          0.65f + 0.20f * static_cast<float>(extent) + 0.13f * area_boost, 0.65f, 0.98f);

      SegmentedObject obj;
      obj.color = color_name;
      obj.shape = shape;
      obj.label = label;
      obj.score = score;
      obj.x1 = static_cast<float>(bbox.x);
      obj.y1 = static_cast<float>(bbox.y);
      obj.x2 = static_cast<float>(bbox.x + bbox.width);
      obj.y2 = static_cast<float>(bbox.y + bbox.height);
      obj.area_px = area;
      obj.vis_rgb = spec.vis_rgb;
      obj.contour = std::move(c);
      results.push_back(std::move(obj));
    }
  }

  std::sort(
      results.begin(),
      results.end(),
      [](const SegmentedObject& a, const SegmentedObject& b) {
        return a.area_px > b.area_px;
      });
  return results;
}

void ColorShapeSegmenter::draw_segmentation_rgb(cv::Mat& rgb_img,
                                                const std::vector<SegmentedObject>& objs,
                                                double proc_ms) const {
  if (!objs.empty()) {
    cv::Mat overlay = rgb_img.clone();
    for (size_t i = 0; i < objs.size(); ++i) {
      const std::vector<std::vector<cv::Point>> single = {objs[i].contour};
      cv::drawContours(overlay, single, 0, objs[i].vis_rgb, cv::FILLED);
    }
    const double alpha = static_cast<double>(std::clamp(cfg_.mask_alpha, 0.0f, 1.0f));
    cv::addWeighted(overlay, alpha, rgb_img, 1.0 - alpha, 0.0, rgb_img);

    for (const auto& obj : objs) {
      const std::vector<std::vector<cv::Point>> single = {obj.contour};
      cv::drawContours(rgb_img, single, 0, obj.vis_rgb, 2, cv::LINE_AA);

      const cv::Point p1(
          static_cast<int>(std::round(obj.x1)),
          static_cast<int>(std::round(obj.y1)));
      const cv::Point p2(
          static_cast<int>(std::round(obj.x2)),
          static_cast<int>(std::round(obj.y2)));
      cv::rectangle(rgb_img, p1, p2, obj.vis_rgb, 1);

      int baseline = 0;
      const cv::Size tsize =
          cv::getTextSize(obj.label, cv::FONT_HERSHEY_SIMPLEX, 0.48, 1, &baseline);
      const int label_y = std::max(p1.y, tsize.height + 6);
      const int label_x = std::clamp(p1.x, 0, std::max(0, rgb_img.cols - tsize.width - 8));
      cv::rectangle(
          rgb_img,
          cv::Point(label_x, label_y - tsize.height - 6),
          cv::Point(label_x + tsize.width + 6, label_y),
          obj.vis_rgb,
          cv::FILLED);
      cv::putText(
          rgb_img,
          obj.label,
          cv::Point(label_x + 3, label_y - 4),
          cv::FONT_HERSHEY_SIMPLEX,
          0.48,
          cv::Scalar(15, 15, 15),
          1,
          cv::LINE_AA);
    }
  }

  char status[96];
  std::snprintf(status, sizeof(status), "SEG | %.1f ms | %zu objs", proc_ms, objs.size());
  cv::rectangle(rgb_img, cv::Point(0, 0), cv::Point(235, 26), cv::Scalar(20, 24, 30), cv::FILLED);
  cv::putText(
      rgb_img,
      status,
      cv::Point(8, 18),
      cv::FONT_HERSHEY_SIMPLEX,
      0.52,
      cv::Scalar(90, 215, 255),
      1,
      cv::LINE_AA);
}

}  // namespace vision_yolo
