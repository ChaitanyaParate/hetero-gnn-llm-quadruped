#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <string>
#include <vector>

namespace lidar_cam_fusion {

struct CameraIntrinsics {
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  int width = 0;
  int height = 0;

  bool valid() const {
    return fx > 1.0 && fy > 1.0 && width > 0 && height > 0;
  }
};

struct Box2D {
  std::string label;
  float score = 0.0f;
  float x1 = 0.0f;
  float y1 = 0.0f;
  float x2 = 0.0f;
  float y2 = 0.0f;
};

struct FusionConfig {
  double min_depth_m = 0.25;
  double max_depth_m = 12.0;
  float core_shrink = 0.15f;
  double fg_quantile = 0.30;
  double depth_band_m = 0.35;
  int min_points = 1;
};

struct FusedObject3D {
  std::string label;
  float score = 0.0f;
  Eigen::Vector3d pos_cam = Eigen::Vector3d::Zero();
  Eigen::Vector3d pos_base = Eigen::Vector3d::Zero();
  Eigen::Vector3d pos_odom = Eigen::Vector3d::Zero();
  Eigen::Vector3d size_odom = Eigen::Vector3d(0.30, 0.30, 0.30);
  double distance_m = 0.0;
  double bearing_deg = 0.0;
  int num_points = 0;
};

class LidarCamFuser {
 public:
  explicit LidarCamFuser(const FusionConfig& cfg = FusionConfig{});

  std::vector<FusedObject3D> fuse(const std::vector<Eigen::Vector3d>& points_lidar,
                                  const std::vector<Box2D>& boxes,
                                  const CameraIntrinsics& cam,
                                  const Eigen::Isometry3d& T_cam_from_lidar,
                                  const Eigen::Isometry3d& T_base_from_cam,
                                  const Eigen::Isometry3d& T_odom_from_cam) const;

  const FusionConfig& config() const { return cfg_; }

 private:
  FusionConfig cfg_;
};

}  // namespace lidar_cam_fusion
