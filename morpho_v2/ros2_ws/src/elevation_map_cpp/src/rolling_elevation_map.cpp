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
  vertical_wall_.assign(static_cast<size_t>(grid_size_ * grid_size_), 0);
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

  // 2. Downsample 3x3 fine blocks -> 35x35 coarse grid using median (prevents stair-edge smearing)
  std::array<float, 9> blk_vals{};
  for (int gx = 0; gx < g_sz; ++gx) {
    for (int gy = 0; gy < g_sz; ++gy) {
      size_t count = 0;
      for (int ox = 0; ox < fine_factor_; ++ox) {
        const int fx = gx * fine_factor_ + ox;
        for (int oy = 0; oy < fine_factor_; ++oy) {
          const int fy = gy * fine_factor_ + oy;
          const float v = fine_z_map_[static_cast<size_t>(fx * f_sz + fy)];
          if (std::isfinite(v) && count < blk_vals.size()) {
            blk_vals[count++] = v;
          }
        }
      }
      const size_t c_idx = static_cast<size_t>(gx * g_sz + gy);
      vertical_wall_[c_idx] = 0;
      if (count > 0) {
        std::sort(blk_vals.begin(), blk_vals.begin() + static_cast<std::ptrdiff_t>(count));
        if (count >= 2 && (blk_vals[count - 1] - blk_vals[0]) > 0.28f) {
          // Preserve vertical wall/obstacle faces (>28 cm jump inside one 15 cm cell)
          // instead of median-erasing them down to floor height, while keeping 14 cm
          // climbable stair risers (2x margin) unblocked.
          z_map_[c_idx] = blk_vals[count - 1];
          vertical_wall_[c_idx] = 1;
        } else {
          const size_t mid = count / 2;
          z_map_[c_idx] =
              (count % 2 == 1) ? blk_vals[mid] : 0.5f * (blk_vals[mid - 1] + blk_vals[mid]);
        }
      } else {
        z_map_[c_idx] = nan;
      }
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
  std::fill(cls_map_.begin(), cls_map_.end(), CellClass::Unknown);

  // 1. Precompute blocked cells: vertical wall faces (>42 cm jump inside a 15 cm cell)
  //    or wall-top cliff rims (>45 cm drop to any 4-connected neighbor).
  //    Climbable stairs and 0.36 m pit rims stay unblocked.
  constexpr std::array<std::pair<int, int>, 4> kDirs = {{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};
  std::vector<uint8_t> blocked_cell(static_cast<size_t>(g_sz * g_sz), 0);
  for (int gx = 0; gx < g_sz; ++gx) {
    for (int gy = 0; gy < g_sz; ++gy) {
      const size_t idx = static_cast<size_t>(gx * g_sz + gy);
      const float zv = z_map_[idx];
      if (!std::isfinite(zv)) {
        continue;
      }
      if (vertical_wall_[idx] != 0) {
        blocked_cell[idx] = 1;
        continue;
      }
      for (const auto& [dx, dy] : kDirs) {
        const int nx = gx + dx;
        const int ny = gy + dy;
        if (nx < 0 || nx >= g_sz || ny < 0 || ny >= g_sz) {
          continue;
        }
        const float zn = z_map_[static_cast<size_t>(nx * g_sz + ny)];
        if (std::isfinite(zn) && (zv - zn) > 0.30f) {
          blocked_cell[idx] = 1;
          break;
        }
      }
    }
  }

  // 2. Gap-tolerant 4-connected BFS reachability from robot footprint patch
  //    Direct neighbor: |dz| <= 0.24 m | Bridge 1 NaN ring gap: |dz| <= 0.26 m
  std::vector<uint8_t> visited(static_cast<size_t>(g_sz * g_sz), 0);
  std::queue<std::pair<int, int>> q;

  const int c = half_;
  for (int rx = std::max(0, c - 2); rx <= std::min(g_sz - 1, c + 2); ++rx) {
    for (int ry = std::max(0, c - 2); ry <= std::min(g_sz - 1, c + 2); ++ry) {
      const size_t r_idx = static_cast<size_t>(rx * g_sz + ry);
      if (std::isfinite(z_map_[r_idx]) && blocked_cell[r_idx] == 0 &&
          std::abs(z_map_[r_idx] - z_support_) <= 0.28f) {
        visited[r_idx] = 1;
        q.emplace(rx, ry);
      }
    }
  }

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
      if (std::isfinite(z_map_[n_idx])) {
        if (!visited[n_idx] && blocked_cell[n_idx] == 0 &&
            std::abs(z_map_[n_idx] - zc) <= 0.24f) {
          visited[n_idx] = 1;
          q.emplace(nx, ny);
        }
      } else {
        // Bridge across a 1-cell NaN LiDAR ring gap
        const int nx2 = cx + 2 * dx;
        const int ny2 = cy + 2 * dy;
        if (nx2 >= 0 && nx2 < g_sz && ny2 >= 0 && ny2 < g_sz) {
          const size_t n2_idx = static_cast<size_t>(nx2 * g_sz + ny2);
          if (std::isfinite(z_map_[n2_idx]) && !visited[n2_idx] && blocked_cell[n2_idx] == 0 &&
              std::abs(z_map_[n2_idx] - zc) <= 0.26f) {
            visited[n2_idx] = 1;
            q.emplace(nx2, ny2);
          }
        }
      }
    }
  }

  // 3. Assign Flat / Stair / Obstacle classes
  //    Visited climbable cells are NEVER overridden as Obstacle.
  for (int gx = 0; gx < g_sz; ++gx) {
    for (int gy = 0; gy < g_sz; ++gy) {
      const size_t idx = static_cast<size_t>(gx * g_sz + gy);
      const float zv = z_map_[idx];
      if (!std::isfinite(zv)) {
        continue;
      }
      if (visited[idx] != 0) {
        float max_step = 0.0f;
        for (const auto& [dx, dy] : kDirs) {
          for (int step_k = 1; step_k <= 2; ++step_k) {
            const int nx = gx + step_k * dx;
            const int ny = gy + step_k * dy;
            if (nx < 0 || nx >= g_sz || ny < 0 || ny >= g_sz) {
              break;
            }
            const size_t n_idx = static_cast<size_t>(nx * g_sz + ny);
            if (std::isfinite(z_map_[n_idx])) {
              if (visited[n_idx] != 0) {
                max_step = std::max(max_step, std::abs(zv - z_map_[n_idx]));
              }
              break;
            }
          }
        }
        cls_map_[idx] = (max_step > 0.055f) ? CellClass::Stair : CellClass::Flat;
      } else if (vertical_wall_[idx] != 0 || zv > z_support_ + 0.25f) {
        cls_map_[idx] = CellClass::Obstacle;
      } else {
        cls_map_[idx] = CellClass::Flat;
      }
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
            // Fill LiDAR ring micro-gaps using 3x3 fine-cell median before coarse fallback
            std::array<float, 9> nb_vals{};
            size_t nb_count = 0;
            for (int ox = -1; ox <= 1; ++ox) {
              const int nfx = fx + ox;
              if (nfx < 0 || nfx >= fine_size_) continue;
              for (int oy = -1; oy <= 1; ++oy) {
                const int nfy = fy + oy;
                if (nfy < 0 || nfy >= fine_size_) continue;
                const float nv = fine_z_map_[static_cast<size_t>(nfx * fine_size_ + nfy)];
                if (std::isfinite(nv) && nb_count < nb_vals.size()) {
                  nb_vals[nb_count++] = nv;
                }
              }
            }
            if (nb_count > 0) {
              std::sort(nb_vals.begin(), nb_vals.begin() + static_cast<std::ptrdiff_t>(nb_count));
              const size_t mid = nb_count / 2;
              z_sampled = (nb_count % 2 == 1)
                              ? nb_vals[mid]
                              : 0.5f * (nb_vals[mid - 1] + nb_vals[mid]);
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
      }

      const float rel_h = (robot_z - z_sampled) - cfg.nominal_base_z;
      scan[out_idx++] = std::clamp(rel_h, -1.0f, 1.0f);
    }
  }

  return scan;
}

std::vector<float> RollingElevationMap::extract_ego_grid(float robot_x,
                                                         float robot_y,
                                                         float robot_z,
                                                         float robot_yaw,
                                                         const EgoGridConfig& cfg) const {
  const int sz = cfg.size;
  const size_t plane = static_cast<size_t>(sz * sz);
  std::vector<float> grid(3u * plane, 0.0f);
  // Default Ch2 to Unknown (0.5)
  for (size_t i = 0; i < plane; ++i) {
    grid[2u * plane + i] = 0.5f;
  }

  const float half_f = 0.5f * static_cast<float>(sz - 1);
  const float cy = std::cos(robot_yaw);
  const float sy = std::sin(robot_yaw);
  const float z_ref = initialized_ ? z_support_ : (robot_z - 0.53f);
  const float inv_z_scale = 1.0f / std::max(cfg.z_scale, 1.0e-4f);

  // Row-major indexing="ij": ix outer (-2.40 rear -> +2.40 front), iy inner (-2.40 right -> +2.40 left)
  for (int ix = 0; ix < sz; ++ix) {
    const float lx = (static_cast<float>(ix) - half_f) * cfg.resolution;
    for (int iy = 0; iy < sz; ++iy) {
      const float ly = (static_cast<float>(iy) - half_f) * cfg.resolution;
      const float wx = robot_x + cy * lx - sy * ly;
      const float wy = robot_y + sy * lx + cy * ly;

      const size_t idx = static_cast<size_t>(ix * sz + iy);
      if (!initialized_) {
        continue;
      }

      const int gx = static_cast<int>(std::floor(wx / res_)) - origin_ix_ + half_;
      const int gy = static_cast<int>(std::floor(wy / res_)) - origin_iy_ + half_;
      if (gx < 0 || gx >= grid_size_ || gy < 0 || gy >= grid_size_) {
        continue;
      }

      const size_t map_idx = static_cast<size_t>(gx * grid_size_ + gy);
      const float zv = z_map_[map_idx];
      const CellClass cls = cls_map_[map_idx];
      if (!std::isfinite(zv) || cls == CellClass::Unknown) {
        continue;
      }

      grid[0u * plane + idx] = std::clamp((zv - z_ref) * inv_z_scale, -1.0f, 1.0f);
      grid[1u * plane + idx] = (cls == CellClass::Stair) ? 1.0f : 0.0f;
      grid[2u * plane + idx] = (cls == CellClass::Obstacle) ? 1.0f : 0.0f;
    }
  }

  return grid;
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
