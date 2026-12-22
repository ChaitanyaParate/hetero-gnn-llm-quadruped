#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "lidar_cam_fusion_cpp/lidar_cam_fuser.hpp"

using namespace lidar_cam_fusion;

namespace {

constexpr double kPi = 3.14159265358979323846;

CameraIntrinsics make_anymal_cam() {
  CameraIntrinsics cam;
  cam.width = 640;
  cam.height = 480;
  cam.fy = 0.5 * 480.0 / std::tan(0.5 * 65.0 * kPi / 180.0);
  cam.fx = cam.fy;
  cam.cx = 320.0;
  cam.cy = 240.0;
  return cam;
}

Eigen::Isometry3d make_base_from_cam() {
  // head_cam pos=(0.38, 0, 0.08), optical frame: +X right (0,-1,0), +Y down (0,0,-1), +Z fwd (1,0,0)
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  Eigen::Matrix3d R;
  R.col(0) = Eigen::Vector3d(0.0, -1.0, 0.0);
  R.col(1) = Eigen::Vector3d(0.0, 0.0, -1.0);
  R.col(2) = Eigen::Vector3d(1.0, 0.0, 0.0);
  T.linear() = R;
  T.translation() = Eigen::Vector3d(0.38, 0.0, 0.08);
  return T;
}

Eigen::Isometry3d make_base_from_lidar() {
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.translation() = Eigen::Vector3d(0.25, 0.0, 0.15);
  return T;
}

}  // namespace

TEST(LidarCamFuserTest, ProjectsKnownPointToExactPixelAndRecovers3DPosition) {
  const auto cam = make_anymal_cam();
  const auto T_base_from_cam = make_base_from_cam();
  const auto T_base_from_lidar = make_base_from_lidar();
  const auto T_cam_from_lidar = T_base_from_cam.inverse() * T_base_from_lidar;

  // Target in base frame: x=2.38 m forward, y=-0.50 m right, z=0.08 m (camera horizon)
  // In cam optical frame: (+0.50, 0.0, +2.00) -> u = fx * 0.25 + 320, v = 240
  const Eigen::Vector3d p_base_gt(2.38, -0.50, 0.08);
  const Eigen::Vector3d p_lidar = T_base_from_lidar.inverse() * p_base_gt;
  const double u_gt = cam.fx * (0.50 / 2.00) + cam.cx;
  const double v_gt = cam.cy;

  std::vector<Eigen::Vector3d> cloud = {p_lidar};
  Box2D box{"green_sphere (plant)", 0.92f,
            static_cast<float>(u_gt - 25.0), static_cast<float>(v_gt - 25.0),
            static_cast<float>(u_gt + 25.0), static_cast<float>(v_gt + 25.0)};

  LidarCamFuser fuser;
  const auto out = fuser.fuse(cloud, {box}, cam, T_cam_from_lidar, T_base_from_cam, T_base_from_cam);

  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].label, "green_sphere (plant)");
  EXPECT_NEAR(out[0].pos_base.x(), p_base_gt.x(), 1.0e-3);
  EXPECT_NEAR(out[0].pos_base.y(), p_base_gt.y(), 1.0e-3);
  EXPECT_NEAR(out[0].pos_base.z(), p_base_gt.z(), 1.0e-3);
  EXPECT_NEAR(out[0].distance_m, std::hypot(2.38, -0.50), 1.0e-3);
  EXPECT_NEAR(out[0].bearing_deg, std::atan2(-0.50, 2.38) * 180.0 / kPi, 1.0e-2);
}

TEST(LidarCamFuserTest, RejectsBackgroundWallBehindThinPillar) {
  const auto cam = make_anymal_cam();
  const auto T_base_from_cam = make_base_from_cam();
  const auto T_base_from_lidar = make_base_from_lidar();
  const auto T_cam_from_lidar = T_base_from_cam.inverse() * T_base_from_lidar;
  const auto T_lidar_from_cam = T_cam_from_lidar.inverse();

  std::vector<Eigen::Vector3d> cloud;
  // 12 foreground pillar points at Z=2.0 m
  for (int i = 0; i < 12; ++i) {
    const double y = -0.10 + 0.018 * static_cast<double>(i);
    cloud.push_back(T_lidar_from_cam * Eigen::Vector3d(0.0, y, 2.0));
  }
  // 25 background wall points at Z=6.0 m inside the exact same 2D box
  for (int i = 0; i < 25; ++i) {
    const double x = -0.12 + 0.010 * static_cast<double>(i);
    cloud.push_back(T_lidar_from_cam * Eigen::Vector3d(x, 0.0, 6.0));
  }

  Box2D box{"red_pillar", 0.88f, 290.0f, 180.0f, 350.0f, 300.0f};
  LidarCamFuser fuser;
  const auto out = fuser.fuse(cloud, {box}, cam, T_cam_from_lidar, T_base_from_cam, T_base_from_cam);

  ASSERT_EQ(out.size(), 1u);
  EXPECT_NEAR(out[0].pos_cam.z(), 2.0, 0.08);
  EXPECT_EQ(out[0].num_points, 12);
}

TEST(LidarCamFuserTest, IgnoresPointsBehindCameraAndOutOfBounds) {
  const auto cam = make_anymal_cam();
  const auto T_base_from_cam = make_base_from_cam();
  const auto T_base_from_lidar = make_base_from_lidar();
  const auto T_cam_from_lidar = T_base_from_cam.inverse() * T_base_from_lidar;
  const auto T_lidar_from_cam = T_cam_from_lidar.inverse();

  std::vector<Eigen::Vector3d> cloud = {
      T_lidar_from_cam * Eigen::Vector3d(0.0, 0.0, -2.0),   // Behind camera
      T_lidar_from_cam * Eigen::Vector3d(10.0, 0.0, 1.0),   // Way outside right FOV
      T_lidar_from_cam * Eigen::Vector3d(0.0, 10.0, 1.0),   // Way outside bottom FOV
  };

  Box2D box{"orange_cone", 0.85f, 0.0f, 0.0f, 640.0f, 480.0f};
  LidarCamFuser fuser;
  const auto out = fuser.fuse(cloud, {box}, cam, T_cam_from_lidar, T_base_from_cam, T_base_from_cam);

  EXPECT_TRUE(out.empty());
}
