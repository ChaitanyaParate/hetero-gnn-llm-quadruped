#include "vision_yolo_cpp/yolo_onnx_detector.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace vision_yolo {

namespace {

float compute_iou(const Detection2DResult& a, const Detection2DResult& b) {
  const float ix1 = std::max(a.x1, b.x1);
  const float iy1 = std::max(a.y1, b.y1);
  const float ix2 = std::min(a.x2, b.x2);
  const float iy2 = std::min(a.y2, b.y2);
  const float iw = std::max(0.0f, ix2 - ix1);
  const float ih = std::max(0.0f, iy2 - iy1);
  const float inter = iw * ih;
  const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
  const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
  const float uni = area_a + area_b - inter;
  return (uni > 1.0e-6f) ? (inter / uni) : 0.0f;
}

cv::Scalar color_for_class(int class_id) {
  const int r = (37 * class_id + 90) % 255;
  const int g = (97 * class_id + 140) % 255;
  const int b = (53 * class_id + 200) % 255;
  return cv::Scalar(r, g, b);
}

}  // namespace

const std::array<const char*, 80>& coco_class_names() {
  static constexpr std::array<const char*, 80> kNames = {
      "person",        "bicycle",      "car",           "motorcycle",    "airplane",
      "bus",           "train",        "truck",         "boat",          "traffic light",
      "fire hydrant",  "stop sign",    "parking meter", "bench",         "bird",
      "cat",           "dog",          "horse",         "sheep",         "cow",
      "elephant",      "bear",         "zebra",         "giraffe",       "backpack",
      "umbrella",      "handbag",      "tie",           "suitcase",      "frisbee",
      "skis",          "snowboard",    "sports ball",   "kite",          "baseball bat",
      "baseball glove","skateboard",   "surfboard",     "tennis racket", "bottle",
      "wine glass",    "cup",          "fork",          "knife",         "spoon",
      "bowl",          "banana",       "apple",         "sandwich",      "orange",
      "broccoli",      "carrot",       "hot dog",       "pizza",         "donut",
      "cake",          "chair",        "couch",         "potted plant",  "bed",
      "dining table",  "toilet",       "tv",            "laptop",        "mouse",
      "remote",        "keyboard",     "cell phone",    "microwave",     "oven",
      "toaster",       "sink",         "refrigerator",  "book",          "clock",
      "vase",          "scissors",     "teddy bear",    "hair drier",    "toothbrush"};
  return kNames;
}

LetterboxTransform letterbox_rgb(const cv::Mat& src_rgb,
                                 cv::Mat& dst_rgb,
                                 int dst_w,
                                 int dst_h) {
  if (src_rgb.empty() || src_rgb.channels() != 3) {
    throw std::invalid_argument("letterbox_rgb expects non-empty 3-channel RGB image");
  }
  const int src_w = src_rgb.cols;
  const int src_h = src_rgb.rows;
  const float scale = std::min(
      static_cast<float>(dst_w) / static_cast<float>(src_w),
      static_cast<float>(dst_h) / static_cast<float>(src_h));
  const int new_w = std::max(1, static_cast<int>(std::round(static_cast<float>(src_w) * scale)));
  const int new_h = std::max(1, static_cast<int>(std::round(static_cast<float>(src_h) * scale)));
  const int pad_x = (dst_w - new_w) / 2;
  const int pad_y = (dst_h - new_h) / 2;

  dst_rgb.create(dst_h, dst_w, CV_8UC3);
  dst_rgb.setTo(cv::Scalar(114, 114, 114));
  cv::Mat roi = dst_rgb(cv::Rect(pad_x, pad_y, new_w, new_h));
  cv::resize(src_rgb, roi, cv::Size(new_w, new_h), 0.0, 0.0, cv::INTER_LINEAR);

  return LetterboxTransform{scale, pad_x, pad_y};
}

std::vector<Detection2DResult> decode_yolov8_output(const float* data,
                                                    int dim1,
                                                    int dim2,
                                                    int orig_w,
                                                    int orig_h,
                                                    const LetterboxTransform& lb,
                                                    float conf_thresh,
                                                    float iou_thresh) {
  if (!data || dim1 <= 0 || dim2 <= 0) {
    return {};
  }

  // Auto-detect YOLOv8 output layout: [4+C, N] (e.g. [84, 8400]) vs [N, 4+C]
  const bool channels_first = (dim1 < dim2);
  const int channels = channels_first ? dim1 : dim2;
  const int num_boxes = channels_first ? dim2 : dim1;
  const int num_classes = channels - 4;
  if (num_classes <= 0 || num_boxes <= 0) {
    return {};
  }

  const auto& names = coco_class_names();
  const float inv_scale = 1.0f / std::max(lb.scale, 1.0e-6f);
  const float max_x = static_cast<float>(orig_w);
  const float max_y = static_cast<float>(orig_h);

  std::vector<Detection2DResult> candidates;
  candidates.reserve(64);

  auto read_val = [data, channels_first, channels, num_boxes](int c, int i) -> float {
    return channels_first ? data[c * num_boxes + i] : data[i * channels + c];
  };

  for (int i = 0; i < num_boxes; ++i) {
    int best_cls = -1;
    float best_score = conf_thresh;
    for (int c = 0; c < num_classes; ++c) {
      const float s = read_val(4 + c, i);
      if (s > best_score) {
        best_score = s;
        best_cls = c;
      }
    }
    if (best_cls < 0) {
      continue;
    }

    const float cx = read_val(0, i);
    const float cy = read_val(1, i);
    const float bw = read_val(2, i);
    const float bh = read_val(3, i);

    const float x1 = std::clamp((cx - 0.5f * bw - static_cast<float>(lb.pad_x)) * inv_scale, 0.0f, max_x);
    const float y1 = std::clamp((cy - 0.5f * bh - static_cast<float>(lb.pad_y)) * inv_scale, 0.0f, max_y);
    const float x2 = std::clamp((cx + 0.5f * bw - static_cast<float>(lb.pad_x)) * inv_scale, 0.0f, max_x);
    const float y2 = std::clamp((cy + 0.5f * bh - static_cast<float>(lb.pad_y)) * inv_scale, 0.0f, max_y);

    if (x2 <= x1 || y2 <= y1) {
      continue;
    }

    Detection2DResult det;
    det.class_id = best_cls;
    det.label = (best_cls >= 0 && best_cls < static_cast<int>(names.size()))
                    ? std::string(names[static_cast<size_t>(best_cls)])
                    : ("class_" + std::to_string(best_cls));
    det.score = best_score;
    det.x1 = x1;
    det.y1 = y1;
    det.x2 = x2;
    det.y2 = y2;
    candidates.push_back(std::move(det));
  }

  std::sort(
      candidates.begin(),
      candidates.end(),
      [](const Detection2DResult& a, const Detection2DResult& b) {
        return a.score > b.score;
      });

  std::vector<Detection2DResult> kept;
  kept.reserve(std::min<size_t>(candidates.size(), 64));
  for (const auto& cand : candidates) {
    bool suppressed = false;
    for (const auto& k : kept) {
      if (k.class_id == cand.class_id && compute_iou(k, cand) > iou_thresh) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.push_back(cand);
    }
  }
  return kept;
}

void draw_detections_rgb(cv::Mat& rgb_img,
                         const std::vector<Detection2DResult>& dets,
                         double infer_ms) {
  for (const auto& det : dets) {
    const cv::Scalar color = color_for_class(det.class_id);
    const cv::Point p1(static_cast<int>(std::round(det.x1)), static_cast<int>(std::round(det.y1)));
    const cv::Point p2(static_cast<int>(std::round(det.x2)), static_cast<int>(std::round(det.y2)));
    cv::rectangle(rgb_img, p1, p2, color, 2);

    char text[96];
    std::snprintf(text, sizeof(text), "%s %.0f%%", det.label.c_str(), det.score * 100.0f);
    int baseline = 0;
    const cv::Size tsize = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
    const int label_y = std::max(p1.y, tsize.height + 6);
    cv::rectangle(
        rgb_img,
        cv::Point(p1.x, label_y - tsize.height - 6),
        cv::Point(p1.x + tsize.width + 6, label_y),
        color,
        cv::FILLED);
    cv::putText(
        rgb_img,
        text,
        cv::Point(p1.x + 3, label_y - 4),
        cv::FONT_HERSHEY_SIMPLEX,
        0.5,
        cv::Scalar(255, 255, 255),
        1,
        cv::LINE_AA);
  }

  char status[96];
  std::snprintf(status, sizeof(status), "YOLO | %.1f ms | %zu objs", infer_ms, dets.size());
  cv::rectangle(rgb_img, cv::Point(0, 0), cv::Point(250, 26), cv::Scalar(20, 24, 30), cv::FILLED);
  cv::putText(
      rgb_img,
      status,
      cv::Point(8, 18),
      cv::FONT_HERSHEY_SIMPLEX,
      0.55,
      cv::Scalar(80, 235, 140),
      1,
      cv::LINE_AA);
}

YoloOnnxDetector::YoloOnnxDetector(const std::string& onnx_path, const YoloConfig& cfg)
    : cfg_(cfg),
      env_(ORT_LOGGING_LEVEL_WARNING, "vision_yolo_cpp"),
      mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
  if (!std::filesystem::exists(onnx_path)) {
    throw std::runtime_error(
        "YOLO ONNX model not found at '" + onnx_path +
        "'. Download it manually with:\n"
        "  curl -L https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx -o " +
        onnx_path);
  }

  Ort::SessionOptions opts;
  opts.SetIntraOpNumThreads(cfg_.intra_op_threads > 0 ? cfg_.intra_op_threads : 1);
  opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  session_ = std::make_unique<Ort::Session>(env_, onnx_path.c_str(), opts);

  Ort::AllocatorWithDefaultOptions alloc;
  input_name_ = session_->GetInputNameAllocated(0, alloc).get();
  output_name_ = session_->GetOutputNameAllocated(0, alloc).get();

  const size_t plane = static_cast<size_t>(cfg_.input_height) * static_cast<size_t>(cfg_.input_width);
  input_tensor_.assign(3 * plane, 0.0f);
}

std::vector<Detection2DResult> YoloOnnxDetector::detect_rgb(const cv::Mat& rgb_img) {
  const LetterboxTransform lb =
      letterbox_rgb(rgb_img, letterbox_buf_, cfg_.input_width, cfg_.input_height);

  // Convert HWC uint8 [0..255] RGB to planar NCHW float32 [0..1]
  const int h = cfg_.input_height;
  const int w = cfg_.input_width;
  const size_t plane = static_cast<size_t>(h) * static_cast<size_t>(w);
  constexpr float kInv255 = 1.0f / 255.0f;

  float* ch0 = input_tensor_.data();
  float* ch1 = ch0 + plane;
  float* ch2 = ch1 + plane;

  for (int y = 0; y < h; ++y) {
    const uint8_t* row = letterbox_buf_.ptr<uint8_t>(y);
    const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(w);
    for (int x = 0; x < w; ++x) {
      const size_t idx = row_off + static_cast<size_t>(x);
      ch0[idx] = static_cast<float>(row[3 * x + 0]) * kInv255;
      ch1[idx] = static_cast<float>(row[3 * x + 1]) * kInv255;
      ch2[idx] = static_cast<float>(row[3 * x + 2]) * kInv255;
    }
  }

  const std::array<int64_t, 4> in_shape = {1, 3, h, w};
  Ort::Value in_val = Ort::Value::CreateTensor<float>(
      mem_info_,
      input_tensor_.data(),
      input_tensor_.size(),
      in_shape.data(),
      in_shape.size());

  const char* in_names[1] = {input_name_.c_str()};
  const char* out_names[1] = {output_name_.c_str()};
  auto outputs = session_->Run(Ort::RunOptions{nullptr}, in_names, &in_val, 1, out_names, 1);

  if (outputs.empty() || !outputs[0].IsTensor()) {
    throw std::runtime_error("YOLOv8 ONNX inference returned invalid output tensor");
  }

  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  const auto shape = info.GetShape();
  if (shape.size() != 3) {
    throw std::runtime_error("Expected 3D YOLOv8 output tensor [1, D1, D2]");
  }

  const float* out_ptr = outputs[0].GetTensorData<float>();
  return decode_yolov8_output(
      out_ptr,
      static_cast<int>(shape[1]),
      static_cast<int>(shape[2]),
      rgb_img.cols,
      rgb_img.rows,
      lb,
      cfg_.conf_threshold,
      cfg_.iou_threshold);
}

}  // namespace vision_yolo
