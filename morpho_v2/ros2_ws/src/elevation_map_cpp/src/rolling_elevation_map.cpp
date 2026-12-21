#include "elevation_map_cpp/rolling_elevation_map.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <queue>
#include <utility>

namespace elevation_map {

RollingElevationMap::RollingElevationMap(int grid_size,
                                         float resolution,
                                         int fine_factor)
    : grid_size_(grid_size),
      half_(grid_size / 2),
      res_(resolution),
      fine_factor_(fine_factor),
      fine_res_(resolution / static_cast<float>(fine_factor)),
      fine_size_(grid_size * fine_factor) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  fine_z_map_.assign(static_cast<size_t>(fine_size_ * fine_size_), nan);
  z_map_.assign(static_cast<size_t>(grid_size_ * grid_size_), nan);
  cls_map_.assign(static_cast<size_t>(grid_size_ * grid_size_), CellClass::Unknown);
}

void RollingElevationMap::shift_to(int new_ox, int new_oy) {
  if (!initialized_) {
    origin_ix_ = new_ox;
    origin_iy_ = new_oy;
    initialized_ = true;
    return;
  }

  const int dx = new_ox - origin_ix_;
  const int dy = new_oy - origin_iy_;
  if (dx == 0 && dy == 0) {
    return;
  }

  const int f_sz = fine_size_;
  const int fdx = dx * fine_factor_;
  const int fdy = dy * fine_factor_;

  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> new_fz(static_cast<size_t>(f_sz * f_sz), nan);

  const int src_x0 = std::max(0, fdx);
  const int src_x1 = std::min(f_sz, f_sz + fdx);
  const int src_y0 = std::max(0, fdy);
  const int src_y1 = std::min(f_sz, f_sz + fdy);

  if (src_x0 < src_x1 && src_y0 < src_y1) {
    for (int sx = src_x0; sx < src_x1; ++sx) {
      const int dx_i = sx - fdx;
      for (int sy = src_y0; sy < src_y1; ++sy) {
        const int dy_i = sy - fdy;
        new_fz[static_cast<size_t>(dx_i * f_sz + dy_i)] =
            fine_z_map_[static_cast<size_t>(sx * f_sz + sy)];
      }
    }
  }

  fine_z_map_.swap(new_fz);
  origin_ix_ = new_ox;
  origin_iy_ = new_oy;
}

void RollingElevationMap::update_points(const std::vector<Eigen::Vector3f>& world_points,
                                        float robot_x,
                                        float robot_y,
                                        float robot_z) {
  const int new_ox = static_cast<int>(std::floor(robot_x / res_));
  const int new_oy = static_cast<int>(std::floor(robot_y / res_));
  shift_to(new_ox, new_oy);

  const float fine_x0 = static_cast<float>(origin_ix_ - half_) * res_;
  const float fine_y0 = static_cast<float>(origin_iy_ - half_) * res_;
  const int f_sz = fine_size_;
  const int g_sz = grid_size_;
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();

  // 1. Per-sweep max elevation in the 0.05 m fine grid (ignoring points > robot_z + 1.5 m)
  std::vector<float> sweep_max(static_cast<size_t>(f_sz * f_sz), neg_inf);
  for (const auto& pt : world_points) {
    if (!std::isfinite(pt.x()) || !std::isfinite(pt.y()) || !std::isfinite(pt.z())) {
      continue;
    }
    if (pt.z() >= robot_z + 1.5f) {
      continue;
    }
    const int fx = static_cast<int>(std::floor((pt.x() - fine_x0) / fine_res_));
    const int fy = static_cast<int>(std::floor((pt.y() - fine_y0) / fine_res_));
    if (fx >= 0 && fx < f_sz && fy >= 0 && fy < f_sz) {
      const size_t idx = static_cast<size_t>(fx * f_sz + fy);
      if (pt.z() > sweep_max[idx]) {
        sweep_max[idx] = pt.z();
      }
    }
  }

  for (size_t i = 0; i < sweep_max.size(); ++i) {
    if (std::isfinite(sweep_max[i])) {
      fine_z_map_[i] = sweep_max[i];
    }
  }

  // 2. Downsample 3x3 fine blocks -> 35x35 coarse grid (max finite value per block)
  for (int gx = 0; gx < g_sz; ++gx) {
    for (int gy = 0; gy < g_sz; ++gy) {
      float block_max = neg_inf;
      for (int ox = 0; ox < fine_factor_; ++ox) {
        const int fx = gx * fine_factor_ + ox;
        for (int oy = 0; oy < fine_factor_; ++oy) {
          const int fy = gy * fine_factor_ + oy;
          const float v = fine_z_map_[static_cast<size_t>(fx * f_sz + fy)];
          if (std::isfinite(v) && v > block_max) {
            block_max = v;
          }
        }
      }
      z_map_[static_cast<size_t>(gx * g_sz + gy)] =
          std::isfinite(block_max) ? block_max : nan;
    }
  }

  // 3. Estimate local support plane height under the robot footprint (5x5 center patch)
  std::vector<float> patch;
  patch.reserve(25);
  const int c = half_;
  for (int gx = std::max(0, c - 2); gx <= std::min(g_sz - 1, c + 2); ++gx) {
    for (int gy = std::max(0, c - 2); gy <= std::min(g_sz - 1, c + 2); ++gy) {
      const float v = z_map_[static_cast<size_t>(gx * g_sz + gy)];
      if (std::isfinite(v) && v < robot_z - 0.20f) {
        patch.push_back(v);
      }
    }
  }

  if (!patch.empty()) {
    const size_t mid = patch.size() / 2;
    std::nth_element(patch.begin(), patch.begin() + static_cast<std::ptrdiff_t>(mid), patch.end());
    float med = patch[mid];
    if (patch.size() % 2 == 0) {
      const float lower_max =
          *std::max_element(patch.begin(), patch.begin() + static_cast<std::ptrdiff_t>(mid));
      med = 0.5f * (lower_max + med);
    }
    z_support_ = med;
  } else {
    z_support_ = robot_z - 0.56f;
  }

  classify_traversability();
}

void RollingElevationMap::classify_traversability() {
  const int g_sz = grid_size_;
  const float pos_inf = std::numeric_limits<float>::infinity();
  std::fill(cls_map_.begin(), cls_map_.end(), CellClass::Unknown);

  // 1. Compute 8-neighbor minimum height to detect local step risers
  std::vector<float> local_step(static_cast<size_t>(g_sz * g_sz), 0.0f);
  for (int gx = 0; gx < g_sz; ++gx) {
    for (int gy = 0; gy < g_sz; ++gy) {
      const float zc = z_map_[static_cast<size_t>(gx * g_sz + gy)];
      if (!std::isfinite(zc)) {
        continue;
      }
      float nb_min = pos_inf;
      for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
          if (dx == 0 && dy == 0) {
            continue;
          }
          const int nx = gx + dx;
          const int ny = gy + dy;
          if (nx >= 0 && nx < g_sz && ny >= 0 && ny < g_sz) {
            const float zn = z_map_[static_cast<size_t>(nx * g_sz + ny)];
            if (std::isfinite(zn) && zn < nb_min) {
              nb_min = zn;
            }
          }
        }
      }
      if (std::isfinite(nb_min)) {
        local_step[static_cast<size_t>(gx * g_sz + gy)] = std::max(0.0f, zc - nb_min);
      }
    }
  }

  // 2. 4-connected BFS reachability from robot center allowing steps <= 0.22 m
  std::vector<uint8_t> visited(static_cast<size_t>(g_sz * g_sz), 0);
  std::queue<std::pair<int, int>> q;

  const int c = half_;
  const size_t c_idx = static_cast<size_t>(c * g_sz + c);
  if (std::isfinite(z_map_[c_idx]) && std::abs(z_map_[c_idx] - z_support_) <= 0.30f) {
    visited[c_idx] = 1;
    q.emplace(c, c);
  } else {
    for (int rx = std::max(0, c - 2); rx <= std::min(g_sz - 1, c + 2); ++rx) {
      for (int ry = std::max(0, c - 2); ry <= std::min(g_sz - 1, c + 2); ++ry) {
        const size_t r_idx = static_cast<size_t>(rx * g_sz + ry);
        if (std::isfinite(z_map_[r_idx]) && std::abs(z_map_[r_idx] - z_support_) <= 0.25f) {
          visited[r_idx] = 1;
          q.emplace(rx, ry);
        }
      }
    }
  }

  constexpr std::array<std::pair<int, int>, 4> kDirs = {{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};
  while (!q.empty()) {
    const auto [cx, cy] = q.front();
    q.pop();
    const float zc = z_map_[static_cast<size_t>(cx * g_sz + cy)];
    for (const auto& [dx, dy] : kDirs) {
      const int nx = cx + dx;
      const int ny = cy + dy;
      if (nx < 0 || nx >= g_sz || ny < 0 || ny >= g_sz) {
        continue;
      }
      const size_t n_idx = static_cast<size_t>(nx * g_sz + ny);
      if (visited[n_idx] || !std::isfinite(z_map_[n_idx])) {
        continue;
      }
      if (std::abs(z_map_[n_idx] - zc) <= 0.22f) {
        visited[n_idx] = 1;
        q.emplace(nx, ny);
      }
    }
  }

  // 3. Assign Flat / Stair / Obstacle classes
  for (size_t i = 0; i < cls_map_.size(); ++i) {
    const float zv = z_map_[i];
    if (!std::isfinite(zv)) {
      continue;
    }
    const float step = local_step[i];
    const bool is_visited = (visited[i] != 0);

    if (is_visited) {
      cls_map_[i] = (step > 0.06f && step <= 0.22f) ? CellClass::Stair : CellClass::Flat;
    }
    const bool is_obs = (!is_visited && zv > z_support_ + 0.25f) || (step > 0.25f);
    if (is_obs) {
      cls_map_[i] = CellClass::Obstacle;
    }
  }
}

std::vector<float> RollingElevationMap::extract_heightscan(float robot_x,
                                                           float robot_y,
                                                           float robot_z,
                                                           float robot_yaw,
                                                           const ScanConfig& cfg) const {
  std::vector<float> scan(static_cast<size_t>(cfg.nx * cfg.ny), 0.0f);
  const float cy = std::cos(robot_yaw);
  const float sy = std::sin(robot_yaw);
  const float fine_x0 = static_cast<float>(origin_ix_ - half_) * res_;
  const float fine_y0 = static_cast<float>(origin_iy_ - half_) * res_;

  // Row-major indexing="ij": ix outer, iy inner (matches terrain_arena.py build_scan_offsets)
  size_t out_idx = 0;
  for (int ix = 0; ix < cfg.nx; ++ix) {
    const float lx = cfg.x_min + static_cast<float>(ix) * cfg.dx;
    for (int iy = 0; iy < cfg.ny; ++iy) {
      const float ly = cfg.y_min + static_cast<float>(iy) * cfg.dy;
      const float wx = robot_x + cy * lx - sy * ly;
      const float wy = robot_y + sy * lx + cy * ly;

      float z_sampled = z_support_;
      if (initialized_) {
        const int fx = static_cast<int>(std::floor((wx - fine_x0) / fine_res_));
        const int fy = static_cast<int>(std::floor((wy - fine_y0) / fine_res_));
        if (fx >= 0 && fx < fine_size_ && fy >= 0 && fy < fine_size_) {
          const float fval = fine_z_map_[static_cast<size_t>(fx * fine_size_ + fy)];
          if (std::isfinite(fval)) {
            z_sampled = fval;
          } else {
            const int gx = fx / fine_factor_;
            const int gy = fy / fine_factor_;
            const float cval = z_map_[static_cast<size_t>(gx * grid_size_ + gy)];
            if (std::isfinite(cval)) {
              z_sampled = cval;
            }
          }
        }
      }

      const float rel_h = (robot_z - z_sampled) - cfg.nominal_base_z;
      scan[out_idx++] = std::clamp(rel_h, -1.0f, 1.0f);
    }
  }

  return scan;
}

float RollingElevationMap::z_at(int gx, int gy) const {
  return z_map_[static_cast<size_t>(gx * grid_size_ + gy)];
}

CellClass RollingElevationMap::class_at(int gx, int gy) const {
  return cls_map_[static_cast<size_t>(gx * grid_size_ + gy)];
}

Eigen::Vector2f RollingElevationMap::grid_to_world(int gx, int gy) const {
  const float wx = static_cast<float>(gx - half_ + origin_ix_) * res_ + 0.5f * res_;
  const float wy = static_cast<float>(gy - half_ + origin_iy_) * res_ + 0.5f * res_;
  return Eigen::Vector2f(wx, wy);
}

}  // namespace elevation_map
