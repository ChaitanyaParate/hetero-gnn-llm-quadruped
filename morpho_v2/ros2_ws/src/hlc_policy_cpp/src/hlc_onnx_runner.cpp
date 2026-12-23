#include "hlc_policy_cpp/hlc_onnx_runner.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <stdexcept>

namespace hlc_policy {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;

std::string trim_and_upper(const std::string& raw) {
  size_t b = 0;
  size_t e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  std::string out;
  out.reserve(e - b);
  for (size_t i = b; i < e; ++i) {
    out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(raw[i]))));
  }
  return out;
}

bool find_json_string(const std::string& json, const std::string& key, std::string& value) {
  const std::string pattern = "\"" + key + "\"";
  size_t pos = json.find(pattern);
  if (pos == std::string::npos) return false;
  pos = json.find(':', pos + pattern.size());
  if (pos == std::string::npos) return false;
  ++pos;
  while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
  if (pos >= json.size() || json[pos] != '"') return false;
  const size_t start = ++pos;
  const size_t end = json.find('"', start);
  if (end == std::string::npos) return false;
  value = json.substr(start, end - start);
  return true;
}

bool find_json_float(const std::string& json, const std::string& key, float& value) {
  const std::string pattern = "\"" + key + "\"";
  size_t pos = json.find(pattern);
  if (pos == std::string::npos) return false;
  pos = json.find(':', pos + pattern.size());
  if (pos == std::string::npos) return false;
  ++pos;
  while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
  if (pos >= json.size()) return false;
  char* end_ptr = nullptr;
  const float parsed = std::strtof(json.c_str() + pos, &end_ptr);
  if (end_ptr == json.c_str() + pos || !std::isfinite(parsed)) return false;
  value = parsed;
  return true;
}

int angle_to_ray_bin(float lx, float ly) {
  float ang = std::atan2(ly, lx);
  if (ang < 0.0f) ang += kTwoPi;
  const float scaled = ang * (static_cast<float>(kNumPolarRays) / kTwoPi);
  return static_cast<int>(std::lround(scaled)) % kNumPolarRays;
}

}  // namespace

const char* HlcIntent::mode_name(IntentMode mode) {
  switch (mode) {
    case IntentMode::Stop:
      return "STOP";
    case IntentMode::MoveDir:
      return "MOVE_DIR";
    case IntentMode::Turn:
      return "TURN";
    case IntentMode::ClimbStairs:
      return "CLIMB_STAIRS";
    case IntentMode::Explore:
      return "EXPLORE";
  }
  return "STOP";
}

bool HlcIntent::parse_mode_string(const std::string& str, IntentMode& out) {
  const std::string u = trim_and_upper(str);
  if (u == "STOP" || u == "IDLE" || u == "HALT") {
    out = IntentMode::Stop;
    return true;
  }
  if (u == "MOVE_DIR" || u == "MOVE" || u == "FORWARD") {
    out = IntentMode::MoveDir;
    return true;
  }
  if (u == "TURN" || u == "ROTATE") {
    out = IntentMode::Turn;
    return true;
  }
  if (u == "CLIMB_STAIRS" || u == "CLIMB" || u == "STAIRS") {
    out = IntentMode::ClimbStairs;
    return true;
  }
  if (u == "EXPLORE" || u == "ROAM" || u == "WANDER") {
    out = IntentMode::Explore;
    return true;
  }
  return false;
}

bool HlcIntent::parse_intent_json(const std::string& text, HlcIntent& out) {
  HlcIntent parsed = out;
  std::string mode_str;
  if (text.find('{') == std::string::npos) {
    // Allow plain bare mode strings such as "EXPLORE" or "STOP"
    if (!parse_mode_string(text, parsed.mode)) {
      return false;
    }
    if (parsed.mode == IntentMode::MoveDir) {
      parsed.des_dx = 1.0f;
      parsed.des_dy = 0.0f;
    } else if (parsed.mode == IntentMode::Turn) {
      parsed.des_turn = 1.0f;
    }
    out = parsed;
    return true;
  }

  if (!find_json_string(text, "mode", mode_str) || !parse_mode_string(mode_str, parsed.mode)) {
    return false;
  }

  float tmp = 0.0f;
  if (find_json_float(text, "dx", tmp)) parsed.des_dx = tmp;
  if (find_json_float(text, "dy", tmp)) parsed.des_dy = tmp;
  if (find_json_float(text, "turn", tmp)) parsed.des_turn = std::clamp(tmp, -1.0f, 1.0f);
  if (find_json_float(text, "speed", tmp)) parsed.speed_scale = std::clamp(tmp, 0.3f, 1.0f);
  if (find_json_float(text, "speed_scale", tmp)) parsed.speed_scale = std::clamp(tmp, 0.3f, 1.0f);

  // Friendly fallback if caller sends {"mode":"TURN","turn":0} or {"mode":"MOVE_DIR"}
  if (parsed.mode == IntentMode::MoveDir) {
    const float norm = std::hypot(parsed.des_dx, parsed.des_dy);
    if (norm > 1.0e-4f) {
      parsed.des_dx /= norm;
      parsed.des_dy /= norm;
    } else {
      parsed.des_dx = 1.0f;
      parsed.des_dy = 0.0f;
    }
  }
  if (parsed.mode == IntentMode::Turn && std::abs(parsed.des_turn) < 1.0e-4f) {
    parsed.des_turn = 1.0f;
  }

  out = parsed;
  return true;
}

std::array<float, kIntentDim> HlcIntent::to_vector() const {
  std::array<float, kIntentDim> v{};
  const int idx = std::clamp(static_cast<int>(mode), 0, 4);
  v[static_cast<size_t>(idx)] = 1.0f;

  if (mode == IntentMode::Stop) {
    return v;
  }

  if (mode == IntentMode::MoveDir) {
    const float norm = std::hypot(des_dx, des_dy);
    if (norm > 1.0e-4f) {
      v[5] = des_dx / norm;
      v[6] = des_dy / norm;
    } else {
      v[5] = 1.0f;
      v[6] = 0.0f;
    }
  } else if (mode == IntentMode::Turn) {
    v[7] = std::clamp(des_turn, -1.0f, 1.0f);
  }
  v[8] = std::clamp(speed_scale, 0.3f, 1.0f);
  return v;
}

std::string HlcOutput::to_affordance_json(const HlcIntent& intent, float thresh) const {
  const bool cf = affordances[0] >= thresh;
  const bool cl = affordances[1] >= thresh;
  const bool cr = affordances[2] >= thresh;
  const bool cb = affordances[3] >= thresh;
  const bool sf = affordances[4] >= thresh;
  const bool sl = affordances[5] >= thresh;
  const bool sr = affordances[6] >= thresh;
  const bool blk = affordances[7] >= thresh;

  std::ostringstream summary;
  summary << "clear:[";
  if (cf) summary << "F ";
  if (cl) summary << "L ";
  if (cr) summary << "R ";
  if (cb) summary << "B";
  summary << "] stairs:[";
  if (sf) summary << "F ";
  if (sl) summary << "L ";
  if (sr) summary << "R";
  if (!sf && !sl && !sr) summary << "none";
  summary << "] blocked:" << (blk ? "yes" : "no");

  char buf[768];
  std::snprintf(
      buf,
      sizeof(buf),
      "{\"mode\":\"%s\","
      "\"clear\":{\"front\":%s,\"left\":%s,\"right\":%s,\"back\":%s},"
      "\"stairs\":{\"front\":%s,\"left\":%s,\"right\":%s},"
      "\"blocked\":%s,"
      "\"probs\":[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f],"
      "\"cmd_vel\":[%.3f,%.3f,%.3f],"
      "\"summary\":\"%s\"}",
      HlcIntent::mode_name(intent.mode),
      cf ? "true" : "false",
      cl ? "true" : "false",
      cr ? "true" : "false",
      cb ? "true" : "false",
      sf ? "true" : "false",
      sl ? "true" : "false",
      sr ? "true" : "false",
      blk ? "true" : "false",
      static_cast<double>(affordances[0]),
      static_cast<double>(affordances[1]),
      static_cast<double>(affordances[2]),
      static_cast<double>(affordances[3]),
      static_cast<double>(affordances[4]),
      static_cast<double>(affordances[5]),
      static_cast<double>(affordances[6]),
      static_cast<double>(affordances[7]),
      static_cast<double>(cmd_vel[0]),
      static_cast<double>(cmd_vel[1]),
      static_cast<double>(cmd_vel[2]),
      summary.str().c_str());
  return std::string(buf);
}

std::array<float, kNumPolarRays> compute_polar_rays(
    const std::vector<float>& ego_grid_nchw,
    const std::vector<Eigen::Vector3f>& body_level_lidar_pts,
    float min_wall_z,
    float max_wall_z) {
  std::array<float, kNumPolarRays> ranges{};
  ranges.fill(kPolarMaxRange);

  const bool has_ego = (ego_grid_nchw.size() == kEgoTotalSize);
  const float half_f = 0.5f * static_cast<float>(kEgoSize - 1);

  // Pass 1: Inner 2.40 m exact Obstacle cells from ego_grid (100% stair-immune)
  if (has_ego) {
    const size_t obs_offset = static_cast<size_t>(2 * kEgoPlaneSize);
    for (int ix = 0; ix < kEgoSize; ++ix) {
      const float lx = (static_cast<float>(ix) - half_f) * kEgoRes;
      for (int iy = 0; iy < kEgoSize; ++iy) {
        const size_t cell_idx = static_cast<size_t>(ix * kEgoSize + iy);
        if (ego_grid_nchw[obs_offset + cell_idx] <= 0.75f) {
          continue;
        }
        const float ly = (static_cast<float>(iy) - half_f) * kEgoRes;
        const float r = std::hypot(lx, ly);
        if (r < 0.25f || r >= kPolarMaxRange) {
          continue;
        }
        const int bin = angle_to_ray_bin(lx, ly);
        ranges[static_cast<size_t>(bin)] = std::min(ranges[static_cast<size_t>(bin)], r);
      }
    }
  }

  // Pass 2: Outer 6.0 m torso-height 3D LiDAR wall hits.
  // NEVER discard a torso-height obstacle hit on a Flat cell; only skip points
  // within a 3x3 neighborhood of a known Stair cell so climbable stairs stay immune.
  const size_t stair_offset = static_cast<size_t>(kEgoPlaneSize);
  for (const auto& pt : body_level_lidar_pts) {
    const float lx = pt.x();
    const float ly = pt.y();
    const float z_rel = pt.z();
    if (!std::isfinite(lx) || !std::isfinite(ly) || !std::isfinite(z_rel)) {
      continue;
    }
    if (z_rel < min_wall_z || z_rel > max_wall_z) {
      continue;
    }
    const float r = std::hypot(lx, ly);
    if (r < 0.35f || r >= kPolarMaxRange) {
      continue;
    }

    if (has_ego && std::abs(lx) <= kEgoHalfExtent && std::abs(ly) <= kEgoHalfExtent) {
      const int ix = std::clamp(
          static_cast<int>(std::lround(lx / kEgoRes + half_f)), 0, kEgoSize - 1);
      const int iy = std::clamp(
          static_cast<int>(std::lround(ly / kEgoRes + half_f)), 0, kEgoSize - 1);
      bool near_stair = false;
      for (int dx = -1; dx <= 1 && !near_stair; ++dx) {
        const int nix = ix + dx;
        if (nix < 0 || nix >= kEgoSize) continue;
        for (int dy = -1; dy <= 1; ++dy) {
          const int niy = iy + dy;
          if (niy < 0 || niy >= kEgoSize) continue;
          const size_t n_idx = static_cast<size_t>(nix * kEgoSize + niy);
          if (ego_grid_nchw[stair_offset + n_idx] > 0.5f) {
            near_stair = true;
            break;
          }
        }
      }
      if (near_stair) {
        continue;
      }
    }

    const int bin = angle_to_ray_bin(lx, ly);
    ranges[static_cast<size_t>(bin)] = std::min(ranges[static_cast<size_t>(bin)], r);
  }

  std::array<float, kNumPolarRays> norm_ranges{};
  for (size_t i = 0; i < static_cast<size_t>(kNumPolarRays); ++i) {
    norm_ranges[i] = std::clamp(ranges[i] / kPolarMaxRange, 0.0f, 1.0f);
  }
  return norm_ranges;
}

std::array<float, 3> apply_safety_filter(
    const std::array<float, 3>& raw_cmd,
    const std::array<float, 3>& prev_cmd,
    const std::vector<float>& ego_grid_nchw,
    const std::array<float, kNumPolarRays>& polar_rays,
    float roll_rad,
    float pitch_rad,
    const SafetyFilterConfig& cfg,
    bool* on_stair_out) {
  if (on_stair_out != nullptr) {
    *on_stair_out = false;
  }
  if (!cfg.enabled) {
    return raw_cmd;
  }

  float vx = raw_cmd[0];
  float vy = raw_cmd[1];
  float vw = raw_cmd[2];

  // 1. Detect stair / slope footprint under ANYmal's 4 feet (center 7x7 = +/-0.45 m)
  int stair_cells = 0;
  if (ego_grid_nchw.size() == kEgoTotalSize) {
    const size_t stair_offset = static_cast<size_t>(kEgoPlaneSize);
    for (int ix = 13; ix <= 19; ++ix) {
      for (int iy = 13; iy <= 19; ++iy) {
        if (ego_grid_nchw[stair_offset + static_cast<size_t>(ix * kEgoSize + iy)] > 0.5f) {
          ++stair_cells;
        }
      }
    }
  }
  const bool on_stair = (stair_cells >= 2) ||
                        (std::abs(roll_rad) > cfg.tilt_thresh_rad) ||
                        (std::abs(pitch_rad) > cfg.tilt_thresh_rad);
  if (on_stair_out != nullptr) {
    *on_stair_out = on_stair;
  }

  // 2. Stair-Tread Stability Governor
  if (on_stair) {
    vx = std::clamp(vx, cfg.stair_min_vx, cfg.stair_max_vx);
    vy = std::clamp(vy, -cfg.stair_max_vy, cfg.stair_max_vy);
    vw = std::clamp(vw, -cfg.stair_max_vw, cfg.stair_max_vw);
    if (vx > 0.0f) {
      const float yaw_frac =
          std::clamp(std::abs(vw) / std::max(cfg.stair_max_vw, 0.1f), 0.0f, 1.0f);
      vx *= (1.0f - 0.5f * yaw_frac);
    }
  }

  // 3. Narrow Front-Cone Collision Shield (+/-10 deg so side doorframes never brake doorway entry)
  if (vx > 0.0f) {
    constexpr std::array<int, 3> kFrontBins = {35, 0, 1};
    float front_min_m = kPolarMaxRange;
    for (int bin : kFrontBins) {
      front_min_m = std::min(front_min_m, polar_rays[static_cast<size_t>(bin)] * kPolarMaxRange);
    }
    if (front_min_m < cfg.front_slow_dist_m) {
      const float denom = std::max(cfg.front_slow_dist_m - cfg.front_stop_dist_m, 0.05f);
      const float scale = std::clamp((front_min_m - cfg.front_stop_dist_m) / denom, 0.0f, 1.0f);
      vx *= scale;
    }
  }

  // 3b. Passive Side-Flank Collision Shield (clamps unsafe lateral vy into walls; never adds velocity)
  {
    constexpr std::array<int, 7> kLeftBins = {6, 7, 8, 9, 10, 11, 12};
    constexpr std::array<int, 7> kRightBins = {24, 25, 26, 27, 28, 29, 30};
    float left_min_m = kPolarMaxRange;
    float right_min_m = kPolarMaxRange;
    for (int bin : kLeftBins) {
      left_min_m = std::min(left_min_m, polar_rays[static_cast<size_t>(bin)] * kPolarMaxRange);
    }
    for (int bin : kRightBins) {
      right_min_m = std::min(right_min_m, polar_rays[static_cast<size_t>(bin)] * kPolarMaxRange);
    }
    const float side_denom = std::max(cfg.side_slow_dist_m - cfg.side_stop_dist_m, 0.05f);
    if (vy > 0.0f && left_min_m < cfg.side_slow_dist_m) {
      vy *= std::clamp((left_min_m - cfg.side_stop_dist_m) / side_denom, 0.0f, 1.0f);
    }
    if (vy < 0.0f && right_min_m < cfg.side_slow_dist_m) {
      vy *= std::clamp((right_min_m - cfg.side_stop_dist_m) / side_denom, 0.0f, 1.0f);
    }
  }

  // 4. 10 Hz Command Slew-Rate Limiter
  vx = prev_cmd[0] + std::clamp(vx - prev_cmd[0], -cfg.max_dvx_per_step, cfg.max_dvx_per_step);
  vy = prev_cmd[1] + std::clamp(vy - prev_cmd[1], -cfg.max_dvy_per_step, cfg.max_dvy_per_step);
  vw = prev_cmd[2] + std::clamp(vw - prev_cmd[2], -cfg.max_dvw_per_step, cfg.max_dvw_per_step);

  return {vx, vy, vw};
}

HlcOnnxRunner::HlcOnnxRunner(const std::string& onnx_path, int intra_op_threads)
    : env_(ORT_LOGGING_LEVEL_WARNING, "hlc_policy_cpp"),
      mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
  Ort::SessionOptions opts;
  opts.SetIntraOpNumThreads(intra_op_threads > 0 ? intra_op_threads : 1);
  opts.SetInterOpNumThreads(1);
  opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  session_ = std::make_unique<Ort::Session>(env_, onnx_path.c_str(), opts);
  reset_hidden();
}

void HlcOnnxRunner::reset_hidden() {
  h_state_.fill(0.0f);
}

HlcOutput HlcOnnxRunner::infer(const std::vector<float>& ego_grid_nchw,
                               const std::array<float, kNumPolarRays>& polar_rays,
                               const std::array<float, kProprioDim>& proprio,
                               const HlcIntent& intent) {
  if (ego_grid_nchw.size() != kEgoTotalSize) {
    throw std::invalid_argument("ego_grid must have exactly 3*33*33 = 3267 floats");
  }

  std::array<float, kIntentDim> intent_vec = intent.to_vector();

  const std::array<int64_t, 4> ego_shape = {1, kEgoChannels, kEgoSize, kEgoSize};
  const std::array<int64_t, 3> ray_shape = {1, 1, kNumPolarRays};
  const std::array<int64_t, 2> prop_shape = {1, kProprioDim};
  const std::array<int64_t, 2> int_shape = {1, kIntentDim};
  const std::array<int64_t, 2> h_shape = {1, kHiddenDim};

  std::array<Ort::Value, 5> inputs = {
      Ort::Value::CreateTensor<float>(
          mem_info_,
          const_cast<float*>(ego_grid_nchw.data()),
          ego_grid_nchw.size(),
          ego_shape.data(),
          ego_shape.size()),
      Ort::Value::CreateTensor<float>(
          mem_info_,
          const_cast<float*>(polar_rays.data()),
          polar_rays.size(),
          ray_shape.data(),
          ray_shape.size()),
      Ort::Value::CreateTensor<float>(
          mem_info_,
          const_cast<float*>(proprio.data()),
          proprio.size(),
          prop_shape.data(),
          prop_shape.size()),
      Ort::Value::CreateTensor<float>(
          mem_info_,
          intent_vec.data(),
          intent_vec.size(),
          int_shape.data(),
          int_shape.size()),
      Ort::Value::CreateTensor<float>(
          mem_info_,
          h_state_.data(),
          h_state_.size(),
          h_shape.data(),
          h_shape.size()),
  };

  static constexpr const char* kInputNames[5] = {
      "ego_grid", "polar_rays", "proprio", "intent", "h_in"};
  static constexpr const char* kOutputNames[3] = {
      "cmd_vel", "affordances", "h_out"};

  auto outputs = session_->Run(
      Ort::RunOptions{nullptr},
      kInputNames,
      inputs.data(),
      inputs.size(),
      kOutputNames,
      3);

  if (outputs.size() != 3) {
    throw std::runtime_error("HLC ONNX inference returned unexpected output count");
  }

  HlcOutput out;
  const float* cmd_ptr = outputs[0].GetTensorData<float>();
  const float* aff_ptr = outputs[1].GetTensorData<float>();
  const float* h_ptr = outputs[2].GetTensorData<float>();

  std::copy(cmd_ptr, cmd_ptr + 3, out.cmd_vel.begin());
  std::copy(aff_ptr, aff_ptr + kAffordanceDim, out.affordances.begin());
  std::copy(h_ptr, h_ptr + kHiddenDim, h_state_.begin());
  return out;
}

}  // namespace hlc_policy
