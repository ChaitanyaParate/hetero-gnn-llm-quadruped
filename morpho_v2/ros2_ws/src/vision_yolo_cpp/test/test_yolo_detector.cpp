#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <opencv2/imgproc.hpp>
#include <vector>

#include "vision_yolo_cpp/color_shape_segmenter.hpp"
#include "vision_yolo_cpp/yolo_onnx_detector.hpp"

using namespace vision_yolo;

TEST(YoloDetectorTest, LetterboxPreservesAspectRatio) {
  cv::Mat src(480, 640, CV_8UC3, cv::Scalar(10, 20, 30));
  cv::Mat dst;
  const LetterboxTransform lb = letterbox_rgb(src, dst, 640, 640);

  EXPECT_EQ(dst.cols, 640);
  EXPECT_EQ(dst.rows, 640);
  EXPECT_NEAR(lb.scale, 1.0f, 1.0e-5f);
  EXPECT_EQ(lb.pad_x, 0);
  EXPECT_EQ(lb.pad_y, 80);

  const cv::Vec3b border = dst.at<cv::Vec3b>(10, 10);
  EXPECT_EQ(border[0], 114);
  EXPECT_EQ(border[1], 114);
  EXPECT_EQ(border[2], 114);
}

TEST(YoloDetectorTest, DecodeAndClassAwareNmsBothLayouts) {
  // 3 synthetic boxes in 640x640 letterboxed space from a 640x480 image (pad_y=80, scale=1.0)
  // Box 0: chair (class 56), score 0.90, center (200, 300), size (100, 120)
  // Box 1: chair (class 56), score 0.70, heavily overlapping Box 0 -> suppressed
  // Box 2: potted plant (class 58), score 0.80, overlapping Box 0 -> preserved (different class!)
  const LetterboxTransform lb{1.0f, 0, 80};
  const int C = 84;
  const int N = 100;  // > C so layout auto-detection matches real YOLOv8 [84, 8400] / [8400, 84]

  // Layout 1: [1, 84, 3] (channels-first, standard Ultralytics YOLOv8)
  std::vector<float> cf(static_cast<size_t>(C * N), 0.0f);
  auto set_cf = [&](int c, int i, float v) { cf[static_cast<size_t>(c * N + i)] = v; };
  set_cf(0, 0, 200.0f); set_cf(1, 0, 300.0f); set_cf(2, 0, 100.0f); set_cf(3, 0, 120.0f); set_cf(4 + 56, 0, 0.90f);
  set_cf(0, 1, 205.0f); set_cf(1, 1, 302.0f); set_cf(2, 1, 100.0f); set_cf(3, 1, 120.0f); set_cf(4 + 56, 1, 0.70f);
  set_cf(0, 2, 200.0f); set_cf(1, 2, 300.0f); set_cf(2, 2, 100.0f); set_cf(3, 2, 120.0f); set_cf(4 + 58, 2, 0.80f);

  const auto dets_cf = decode_yolov8_output(cf.data(), C, N, 640, 480, lb, 0.25f, 0.45f);
  ASSERT_EQ(dets_cf.size(), 2u);
  EXPECT_EQ(dets_cf[0].label, "chair");
  EXPECT_NEAR(dets_cf[0].score, 0.90f, 1.0e-5f);
  EXPECT_NEAR(dets_cf[0].x1, 150.0f, 1.0e-3f);
  EXPECT_NEAR(dets_cf[0].y1, 160.0f, 1.0e-3f);  // (300 - 60) - pad_y(80) = 160
  EXPECT_NEAR(dets_cf[0].x2, 250.0f, 1.0e-3f);
  EXPECT_NEAR(dets_cf[0].y2, 280.0f, 1.0e-3f);
  EXPECT_EQ(dets_cf[1].label, "potted plant");

  // Layout 2: [1, 3, 84] (boxes-first)
  std::vector<float> bf(static_cast<size_t>(N * C), 0.0f);
  auto set_bf = [&](int c, int i, float v) { bf[static_cast<size_t>(i * C + c)] = v; };
  set_bf(0, 0, 200.0f); set_bf(1, 0, 300.0f); set_bf(2, 0, 100.0f); set_bf(3, 0, 120.0f); set_bf(4 + 56, 0, 0.90f);
  set_bf(0, 1, 205.0f); set_bf(1, 1, 302.0f); set_bf(2, 1, 100.0f); set_bf(3, 1, 120.0f); set_bf(4 + 56, 1, 0.70f);
  set_bf(0, 2, 200.0f); set_bf(1, 2, 300.0f); set_bf(2, 2, 100.0f); set_bf(3, 2, 120.0f); set_bf(4 + 58, 2, 0.80f);

  const auto dets_bf = decode_yolov8_output(bf.data(), N, C, 640, 480, lb, 0.25f, 0.45f);
  ASSERT_EQ(dets_bf.size(), 2u);
  EXPECT_EQ(dets_bf[0].label, "chair");
  EXPECT_EQ(dets_bf[1].label, "potted plant");
}

TEST(YoloDetectorTest, OptionalRealOnnxSmokeTest) {
  const std::string onnx_path =
      std::string(MORPHO_REPO_ROOT) + "/morpho_v2/exported/yolov8n.onnx";
  if (!std::filesystem::exists(onnx_path)) {
    GTEST_SKIP() << "yolov8n.onnx not yet downloaded at " << onnx_path;
  }

  YoloOnnxDetector detector(onnx_path);
  cv::Mat dummy(480, 640, CV_8UC3, cv::Scalar(120, 120, 120));
  const auto dets = detector.detect_rgb(dummy);
  for (const auto& d : dets) {
    EXPECT_TRUE(std::isfinite(d.x1));
    EXPECT_TRUE(std::isfinite(d.y1));
    EXPECT_TRUE(std::isfinite(d.x2));
    EXPECT_TRUE(std::isfinite(d.y2));
    EXPECT_GE(d.x2, d.x1);
    EXPECT_GE(d.y2, d.y1);
  }
}

TEST(YoloDetectorTest, ColorShapeSegmenterLabelsPrimitives) {
  cv::Mat img(480, 640, CV_8UC3, cv::Scalar(115, 112, 108));  // Neutral low-sat wall background

  // Green circle -> green_sphere (plant)
  cv::circle(img, cv::Point(110, 160), 42, cv::Scalar(46, 148, 61), cv::FILLED);
  // Tall red rectangle -> red_pillar
  cv::rectangle(img, cv::Point(230, 120), cv::Point(280, 320), cv::Scalar(185, 55, 50), cv::FILLED);
  // Blue square -> blue_box (backpack)
  cv::rectangle(img, cv::Point(350, 200), cv::Point(430, 280), cv::Scalar(46, 92, 184), cv::FILLED);
  // Bright orange triangle -> orange_cone
  const std::vector<cv::Point> tri = {
      cv::Point(545, 150), cv::Point(495, 290), cv::Point(595, 290)};
  cv::fillConvexPoly(img, tri, cv::Scalar(242, 115, 20));

  ColorShapeSegmenter seg;
  const auto objs = seg.segment_rgb(img);

  auto has_label = [&objs](const std::string& target) {
    return std::any_of(
        objs.begin(), objs.end(), [&target](const SegmentedObject& o) { return o.label == target; });
  };

  EXPECT_EQ(objs.size(), 4u);
  EXPECT_TRUE(has_label("green_sphere (plant)"));
  EXPECT_TRUE(has_label("red_pillar"));
  EXPECT_TRUE(has_label("blue_box (backpack)"));
  EXPECT_TRUE(has_label("orange_cone"));
}

TEST(YoloDetectorTest, SquaresAndPerspectiveCubesNotClassifiedAsSphere) {
  cv::Mat img(480, 640, CV_8UC3, cv::Scalar(115, 112, 108));

  // Axis-aligned square -> red_box (NOT sphere)
  cv::rectangle(img, cv::Point(40, 140), cv::Point(120, 220), cv::Scalar(185, 55, 50), cv::FILLED);
  // 45-degree rotated square -> blue_box (backpack) (NOT sphere)
  const std::vector<cv::Point> rot_sq = {
      cv::Point(250, 120), cv::Point(330, 200), cv::Point(250, 280), cv::Point(170, 200)};
  cv::fillConvexPoly(img, rot_sq, cv::Scalar(46, 92, 184));
  // 6-vertex perspective 3D cube hexagon -> red_box (NOT sphere)
  const std::vector<cv::Point> cube_hex = {
      cv::Point(470, 120), cv::Point(540, 160), cv::Point(540, 240),
      cv::Point(470, 280), cv::Point(400, 240), cv::Point(400, 160)};
  cv::fillConvexPoly(img, cube_hex, cv::Scalar(185, 55, 50));
  // True circle -> green_sphere (plant)
  cv::circle(img, cv::Point(320, 390), 42, cv::Scalar(46, 148, 61), cv::FILLED);

  ColorShapeSegmenter seg;
  const auto objs = seg.segment_rgb(img);

  ASSERT_EQ(objs.size(), 4u);
  int red_boxes = 0;
  int blue_boxes = 0;
  int green_spheres = 0;
  for (const auto& o : objs) {
    if (o.color == "red") {
      EXPECT_EQ(o.shape, "box");
      EXPECT_EQ(o.label, "red_box");
      ++red_boxes;
    } else if (o.color == "blue") {
      EXPECT_EQ(o.shape, "box");
      EXPECT_EQ(o.label, "blue_box (backpack)");
      ++blue_boxes;
    } else if (o.color == "green") {
      EXPECT_EQ(o.shape, "sphere");
      EXPECT_EQ(o.label, "green_sphere (plant)");
      ++green_spheres;
    }
  }
  EXPECT_EQ(red_boxes, 2);
  EXPECT_EQ(blue_boxes, 1);
  EXPECT_EQ(green_spheres, 1);
}

TEST(YoloDetectorTest, BorderClippedSphereDetectedWhileBorderBoxStaysBox) {
  cv::Mat img(480, 640, CV_8UC3, cv::Scalar(115, 112, 108));

  // Green sphere clipped at top edge (y=0) -> still green_sphere (plant)
  cv::circle(img, cv::Point(320, 35), 65, cv::Scalar(46, 148, 61), cv::FILLED);
  // Red rectangle touching left border (x=0) -> still red_box / red_wide_box (NOT sphere)
  cv::rectangle(img, cv::Point(0, 220), cv::Point(110, 320), cv::Scalar(185, 55, 50), cv::FILLED);

  ColorShapeSegmenter seg;
  const auto objs = seg.segment_rgb(img);

  ASSERT_EQ(objs.size(), 2u);
  bool found_sphere = false;
  bool found_box = false;
  for (const auto& o : objs) {
    if (o.color == "green") {
      EXPECT_EQ(o.shape, "sphere");
      EXPECT_EQ(o.label, "green_sphere (plant)");
      found_sphere = true;
    } else if (o.color == "red") {
      EXPECT_NE(o.shape, "sphere");
      found_box = true;
    }
  }
  EXPECT_TRUE(found_sphere);
  EXPECT_TRUE(found_box);
}
