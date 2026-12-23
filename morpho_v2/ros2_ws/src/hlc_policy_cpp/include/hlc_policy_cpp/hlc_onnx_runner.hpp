#pragma once

#include <Eigen/Core>
#include <array>
#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace hlc_policy {

inline constexpr int kEgoChannels = 3;
inline constexpr int kEgoSize = 33;
inline constexpr float kEgoRes = 0.15f;
inline constexpr float kEgoHalfExtent = 0.5f * static_cast<float>(kEgoSize - 1) * kEgoRes;  // 2.40 m
inline constexpr int kEgoPlaneSize = kEgoSize * kEgoSize;
inline constexpr size_t kEgoTotalSize = static_cast<size_t>(kEgoChannels * kEgoPlaneSize);

inline constexpr int kNumPolarRays = 36;
inline constexpr float kPolarMaxRange = 6.0f;
inline constexpr int kProprioDim = 6;
inline constexpr int kIntentDim = 9;
inline constexpr int kAffordanceDim = 8;
inline constexpr int kHiddenDim = 128;

enum class IntentMode : int {
  Stop = 0,
  MoveDir = 1,
  Turn = 2,
  ClimbStairs = 3,
  Explore = 4,
};

struct HlcIntent {
  IntentMode mode = IntentMode::Stop;
  float des_dx = 1.0f;
  float des_dy = 0.0f;
  float des_turn = 0.0f;
  float speed_scale = 0.85f;

  std::array<float, kIntentDim> to_vector() const;
  static const char* mode_name(IntentMode mode);
  static bool parse_mode_string(const std::string& str, IntentMode& out);
  static bool parse_intent_json(const std::string& text, HlcIntent& out);
};

struct HlcOutput {
  std::array<float, 3> cmd_vel{};
  std::array<float, kAffordanceDim> affordances{};

  std::string to_affordance_json(const HlcIntent& intent, float thresh = 0.5f) const;
};

struct SafetyFilterConfig {
  bool enabled = true;
  float stair_max_vx = 0.58f;
  float stair_min_vx = -0.25f;
  float stair_max_vy = 0.15f;
  float stair_max_vw = 0.55f;
  float tilt_thresh_rad = 0.14f;     // ~8 deg roll/pitch engages stair governor
  float front_slow_dist_m = 0.55f;   // Start braking positive vx below 0.55 m
  float front_stop_dist_m = 0.32f;   // Clamp positive vx to 0 at <= 0.32 m
  float side_slow_dist_m = 0.44f;    // Start braking lateral vy toward a side obstacle below 0.44 m
  float side_stop_dist_m = 0.32f;    // Zero lateral vy into a side obstacle at <= 0.32 m
  float max_dvx_per_step = 0.35f;    // 3.5 m/s^2 @ 10 Hz
  float max_dvy_per_step = 0.22f;    // Prevents lateral stance whip
  float max_dvw_per_step = 0.45f;    // Prevents yaw whip on stair risers
};

// Build normalized 36-ray polar obstacle ring [0, 1] (0..350 deg CCW from +X):
//   Pass 1: inner 2.40 m exact Obstacle cells from ego_grid (100% stair-immune).
//   Pass 2: outer 6.0 m torso-height 3D LiDAR wall hits, skipping any point within
//           a 3x3 neighborhood of a known Stair cell so climbable stairs stay immune.
std::array<float, kNumPolarRays> compute_polar_rays(
    const std::vector<float>& ego_grid_nchw,
    const std::vector<Eigen::Vector3f>& body_level_lidar_pts,
    float min_wall_z = 0.35f,
    float max_wall_z = 1.50f);

// Deterministic kinodynamic safety filter run on 10 Hz HLC outputs before /cmd_vel:
//   1. Stair-tread stability governor (clamps lateral/yaw violence + yaw-coupled vx).
//   2. Front-cone collision shield (brakes forward vx near walls while allowing turn/reverse).
//   3. 10 Hz slew-rate limiter (eliminates instantaneous whip reversals).
std::array<float, 3> apply_safety_filter(
    const std::array<float, 3>& raw_cmd,
    const std::array<float, 3>& prev_cmd,
    const std::vector<float>& ego_grid_nchw,
    const std::array<float, kNumPolarRays>& polar_rays,
    float roll_rad,
    float pitch_rad,
    const SafetyFilterConfig& cfg = SafetyFilterConfig{},
    bool* on_stair_out = nullptr);

class HlcOnnxRunner {
 public:
  explicit HlcOnnxRunner(const std::string& onnx_path, int intra_op_threads = 1);

  void reset_hidden();
  HlcOutput infer(const std::vector<float>& ego_grid_nchw,
                  const std::array<float, kNumPolarRays>& polar_rays,
                  const std::array<float, kProprioDim>& proprio,
                  const HlcIntent& intent);

  const std::array<float, kHiddenDim>& hidden_state() const { return h_state_; }

 private:
  Ort::Env env_;
  Ort::MemoryInfo mem_info_;
  std::unique_ptr<Ort::Session> session_;
  std::array<float, kHiddenDim> h_state_{};
};

}  // namespace hlc_policy
