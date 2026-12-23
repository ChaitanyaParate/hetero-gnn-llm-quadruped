#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <vector>

namespace elevation_map {

enum class CellClass : int8_t {
  Unknown = -1,
  Flat = 0,
  Stair = 1,
  Obstacle = 2
};

struct ScanConfig {
  int nx = 9;
  int ny = 7;
  float dx = 0.15f;
  float dy = 0.15f;
  float x_min = -0.45f;
  float y_min = -0.45f;
  float nominal_base_z = 0.53f;
};

struct EgoGridConfig {
  int size = 33;
  float resolution = 0.15f;
  float z_scale = 1.5f;
};

class RollingElevationMap {
 public:
  explicit RollingElevationMap(int grid_size = 35,
                               float resolution = 0.15f,
                               int fine_factor = 3);

  void update_points(const std::vector<Eigen::Vector3f>& world_points,
                     float robot_x,
                     float robot_y,
                     float robot_z);

  std::vector<float> extract_heightscan(float robot_x,
                                        float robot_y,
                                        float robot_z,
                                        float robot_yaw,
                                        const ScanConfig& cfg = ScanConfig{}) const;

  // Returns flat NCHW [3, size, size] yaw-aligned ego grid matching hlc_env.py / high_level_hlc.onnx:
  //   Ch0: clamp((z - z_ref) / z_scale, -1, 1)  (unknown -> 0.0)
  //   Ch1: Stair mask (1.0 or 0.0)              (unknown -> 0.0)
  //   Ch2: Obstacle=1.0 / Unknown=0.5 / Free=0.0
  std::vector<float> extract_ego_grid(float robot_x,
                                      float robot_y,
                                      float robot_z,
                                      float robot_yaw,
                                      const EgoGridConfig& cfg = EgoGridConfig{}) const;

  int grid_size() const { return grid_size_; }
  int half() const { return half_; }
  float resolution() const { return res_; }
  int fine_size() const { return fine_size_; }
  int origin_ix() const { return origin_ix_; }
  int origin_iy() const { return origin_iy_; }
  bool initialized() const { return initialized_; }
  float z_support() const { return z_support_; }

  float z_at(int gx, int gy) const;
  CellClass class_at(int gx, int gy) const;
  Eigen::Vector2f grid_to_world(int gx, int gy) const;

 private:
  void shift_to(int new_ox, int new_oy);
  void classify_traversability();

  int grid_size_ = 35;
  int half_ = 17;
  float res_ = 0.15f;
  int fine_factor_ = 3;
  float fine_res_ = 0.05f;
  int fine_size_ = 105;

  int origin_ix_ = 0;
  int origin_iy_ = 0;
  bool initialized_ = false;
  float z_support_ = 0.0f;

  // Row-major [x * size + y] matching demo_stairs_avoidance.py
  std::vector<float> fine_z_map_;
  std::vector<float> z_map_;
  std::vector<uint8_t> vertical_wall_;
  std::vector<CellClass> cls_map_;
};

}  // namespace elevation_map
