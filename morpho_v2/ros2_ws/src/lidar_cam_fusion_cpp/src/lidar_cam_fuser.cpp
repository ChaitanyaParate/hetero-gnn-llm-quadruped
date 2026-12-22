#include "lidar_cam_fusion_cpp/lidar_cam_fuser.hpp"

#include <algorithm>
#include <cmath>

namespace lidar_cam_fusion {

namespace {

constexpr double kPi = 3.14159265358979323846;

struct ProjectedPoint {
  double u = 0.0;
  double v = 0.0;
  Eigen::Vector3d p_cam = Eigen::Vector3d::Zero();
};

double compute_median(std::vector<double>& vals) {
  const size_t n = vals.size();
  const size_t mid = n / 2;
  std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
  const double upper = vals[mid];
  if (n % 2 == 1) {
    return upper;
  }
  const double lower = *std::max_element(
      vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid));
  return 0.5 * (lower + upper);
}

}  // namespace

LidarCamFuser::LidarCamFuser(const FusionConfig& cfg) : cfg_(cfg) {}

std::vector<FusedObject3D> LidarCamFuser::fuse(
    const std::vector<Eigen::Vector3d>& points_lidar,
    const std::vector<Box2D>& boxes,
    const CameraIntrinsics& cam,
    const Eigen::Isometry3d& T_cam_from_lidar,
    const Eigen::Isometry3d& T_base_from_cam,
    const Eigen::Isometry3d& T_odom_from_cam) const {
  if (!cam.valid() || points_lidar.empty() || boxes.empty()) {
    return {};
  }

  // 1. Pre-project all valid LiDAR points into head_cam_optical once
  std::vector<ProjectedPoint> projected;
  projected.reserve(points_lidar.size() / 2);

  const double w_lim = static_cast<double>(cam.width);
  const double h_lim = static_cast<double>(cam.height);

  for (const auto& p_l : points_lidar) {
    const Eigen::Vector3d p_c = T_cam_from_lidar * p_l;
    const double z = p_c.z();
    if (!std::isfinite(z) || z < cfg_.min_depth_m || z > cfg_.max_depth_m) {
      continue;
    }
    const double inv_z = 1.0 / z;
    const double u = cam.fx * p_c.x() * inv_z + cam.cx;
    const double v = cam.fy * p_c.y() * inv_z + cam.cy;
    if (u < 0.0 || u >= w_lim || v < 0.0 || v >= h_lim) {
      continue;
    }
    projected.push_back(ProjectedPoint{u, v, p_c});
  }

  if (projected.empty()) {
    return {};
  }

  // 2. Match projected LiDAR points inside each 2D box and cluster foreground depth
  std::vector<FusedObject3D> results;
  results.reserve(boxes.size());

  std::vector<size_t> core_idx;
  std::vector<size_t> full_idx;
  std::vector<double> depths;
  std::vector<double> xs;
  std::vector<double> ys;
  std::vector<double> zs;

  const double shrink = std::clamp(static_cast<double>(cfg_.core_shrink), 0.0, 0.45);
  const double quantile = std::clamp(cfg_.fg_quantile, 0.0, 1.0);

  for (const auto& box : boxes) {
    const double bw = std::max(0.0, static_cast<double>(box.x2 - box.x1));
    const double bh = std::max(0.0, static_cast<double>(box.y2 - box.y1));
    if (bw <= 0.0 || bh <= 0.0) {
      continue;
    }

    const double cx1 = static_cast<double>(box.x1) + shrink * bw;
    const double cy1 = static_cast<double>(box.y1) + shrink * bh;
    const double cx2 = static_cast<double>(box.x2) - shrink * bw;
    const double cy2 = static_cast<double>(box.y2) - shrink * bh;

    core_idx.clear();
    full_idx.clear();
    for (size_t i = 0; i < projected.size(); ++i) {
      const auto& pt = projected[i];
      if (pt.u >= static_cast<double>(box.x1) && pt.u <= static_cast<double>(box.x2) &&
          pt.v >= static_cast<double>(box.y1) && pt.v <= static_cast<double>(box.y2)) {
        full_idx.push_back(i);
        if (pt.u >= cx1 && pt.u <= cx2 && pt.v >= cy1 && pt.v <= cy2) {
          core_idx.push_back(i);
        }
      }
    }

    const auto& chosen = (core_idx.size() >= 3) ? core_idx : full_idx;
    if (static_cast<int>(chosen.size()) < std::max(cfg_.min_points, 1)) {
      continue;
    }

    // Foreground quantile selects the object surface rather than a wall visible behind it
    depths.resize(chosen.size());
    for (size_t k = 0; k < chosen.size(); ++k) {
      depths[k] = projected[chosen[k]].p_cam.z();
    }
    const size_t q_idx =
        static_cast<size_t>(std::floor(quantile * static_cast<double>(depths.size() - 1)));
    std::nth_element(
        depths.begin(), depths.begin() + static_cast<std::ptrdiff_t>(q_idx), depths.end());
    const double z_fg = depths[q_idx];

    xs.clear();
    ys.clear();
    zs.clear();
    Eigen::Vector3d p_min = Eigen::Vector3d::Constant(1.0e9);
    Eigen::Vector3d p_max = Eigen::Vector3d::Constant(-1.0e9);
    int inliers = 0;

    for (const size_t idx : chosen) {
      const Eigen::Vector3d& p_c = projected[idx].p_cam;
      if (std::abs(p_c.z() - z_fg) > cfg_.depth_band_m) {
        continue;
      }
      xs.push_back(p_c.x());
      ys.push_back(p_c.y());
      zs.push_back(p_c.z());

      const Eigen::Vector3d p_o = T_odom_from_cam * p_c;
      p_min = p_min.cwiseMin(p_o);
      p_max = p_max.cwiseMax(p_o);
      ++inliers;
    }

    if (inliers < std::max(cfg_.min_points, 1)) {
      continue;
    }

    FusedObject3D obj;
    obj.label = box.label;
    obj.score = box.score;
    obj.pos_cam = Eigen::Vector3d(compute_median(xs), compute_median(ys), compute_median(zs));
    obj.pos_base = T_base_from_cam * obj.pos_cam;
    obj.pos_odom = T_odom_from_cam * obj.pos_cam;
    obj.distance_m = std::hypot(obj.pos_base.x(), obj.pos_base.y());
    obj.bearing_deg = std::atan2(obj.pos_base.y(), obj.pos_base.x()) * (180.0 / kPi);
    obj.num_points = inliers;

    if (inliers >= 2) {
      const Eigen::Vector3d span = p_max - p_min;
      obj.size_odom = span.cwiseMax(0.18).cwiseMin(2.50);
    } else {
      obj.size_odom = Eigen::Vector3d(0.30, 0.30, 0.30);
    }

    results.push_back(std::move(obj));
  }

  std::sort(
      results.begin(),
      results.end(),
      [](const FusedObject3D& a, const FusedObject3D& b) {
        return a.distance_m < b.distance_m;
      });
  return results;
}

}  // namespace lidar_cam_fusion
