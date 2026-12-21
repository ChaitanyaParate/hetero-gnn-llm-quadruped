#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "elevation_map_cpp/rolling_elevation_map.hpp"

using elevation_map::CellClass;
using elevation_map::RollingElevationMap;
using elevation_map::ScanConfig;

TEST(RollingElevationMapTest, FlatFloorAndStepHeightscan) {
  RollingElevationMap map(35, 0.15f, 3);
  std::vector<Eigen::Vector3f> pts;

  // Dense flat floor at z=0 and a 14 cm riser starting at x >= 0.30 m
  for (float x = -1.5f; x <= 1.5f; x += 0.04f) {
    for (float y = -1.5f; y <= 1.5f; y += 0.04f) {
      const float z = (x >= 0.30f) ? 0.14f : 0.0f;
      pts.emplace_back(x, y, z);
    }
  }

  map.update_points(pts, 0.0f, 0.0f, 0.53f);
  EXPECT_NEAR(map.z_support(), 0.0f, 1e-3f);

  const ScanConfig cfg;
  const std::vector<float> scan = map.extract_heightscan(0.0f, 0.0f, 0.53f, 0.0f, cfg);
  ASSERT_EQ(scan.size(), 63u);

  // ix=0 -> x=-0.45 (flat -> rel_h=0.0); ix=6 -> x=+0.45 (riser -> rel_h=-0.14)
  EXPECT_NEAR(scan[0 * cfg.ny + 3], 0.0f, 1e-3f);
  EXPECT_NEAR(scan[6 * cfg.ny + 3], -0.14f, 1e-3f);
}

TEST(RollingElevationMapTest, StairVsObstacleClassification) {
  RollingElevationMap map(35, 0.15f, 3);
  std::vector<Eigen::Vector3f> pts;

  for (float x = -1.5f; x <= 2.2f; x += 0.05f) {
    for (float y = -1.5f; y <= 1.5f; y += 0.05f) {
      float z = 0.0f;
      if (x >= 0.60f && x < 0.90f && y > -0.6f && y < 0.6f) {
        z = 0.14f;  // Step 1
      } else if (x >= 0.90f && x < 1.20f && y > -0.6f && y < 0.6f) {
        z = 0.28f;  // Step 2
      } else if (x >= 0.60f && x < 0.90f && y <= -0.9f) {
        z = 1.00f;  // Tall wall / obstacle
      }
      pts.emplace_back(x, y, z);
    }
  }

  map.update_points(pts, 0.0f, 0.0f, 0.56f);

  bool saw_stair = false;
  bool saw_obstacle = false;
  bool saw_flat = false;

  for (int gx = 0; gx < map.grid_size(); ++gx) {
    for (int gy = 0; gy < map.grid_size(); ++gy) {
      const Eigen::Vector2f wxy = map.grid_to_world(gx, gy);
      const CellClass cls = map.class_at(gx, gy);
      if (wxy.x() > 0.62f && wxy.x() < 0.88f && std::abs(wxy.y()) < 0.4f) {
        if (cls == CellClass::Stair) saw_stair = true;
      }
      if (wxy.x() > 0.62f && wxy.x() < 0.88f && wxy.y() < -1.0f) {
        if (cls == CellClass::Obstacle) saw_obstacle = true;
      }
      if (std::abs(wxy.x()) < 0.2f && std::abs(wxy.y()) < 0.2f) {
        if (cls == CellClass::Flat) saw_flat = true;
      }
    }
  }

  EXPECT_TRUE(saw_flat);
  EXPECT_TRUE(saw_stair);
  EXPECT_TRUE(saw_obstacle);
}

TEST(RollingElevationMapTest, RollingShiftPreservesBlindSpotMemory) {
  RollingElevationMap map(35, 0.15f, 3);
  std::vector<Eigen::Vector3f> initial_pts;

  // Record a 12 cm step at (0.30, 0.0) while robot is at origin
  for (float x = -0.5f; x <= 0.6f; x += 0.04f) {
    for (float y = -0.5f; y <= 0.5f; y += 0.04f) {
      const float z = (x >= 0.25f && x <= 0.40f && std::abs(y) <= 0.25f) ? 0.12f : 0.0f;
      initial_pts.emplace_back(x, y, z);
    }
  }
  map.update_points(initial_pts, 0.0f, 0.0f, 0.53f);

  // Move robot forward onto the step with ZERO new points (simulating torso blind spot)
  map.update_points({}, 0.30f, 0.0f, 0.53f);

  const std::vector<float> scan = map.extract_heightscan(0.30f, 0.0f, 0.53f, 0.0f);
  // Center cell ix=4 (lx=+0.15? no: -0.45 + 3*0.15 = 0.0 -> ix=3), iy=3 -> world (0.30, 0.0)
  EXPECT_NEAR(scan[3 * 7 + 3], -0.12f, 1e-3f);
}

TEST(RollingElevationMapTest, EightStepStaircaseNeverMarkedObstacle) {
  RollingElevationMap map(35, 0.15f, 3);
  std::vector<Eigen::Vector3f> pts;

  for (float x = -1.0f; x <= 2.95f; x += 0.05f) {
    for (float y = -1.6f; y <= 1.6f; y += 0.05f) {
      if (std::abs(y) >= 1.2f) {
        // Flanking stairwell guard walls
        pts.emplace_back(x, y, 1.20f);
      } else if (x >= 0.45f && x < 2.85f) {
        // Simulate a 1-cell LiDAR ring gap on step 2 (x in [0.75, 0.90))
        if (x >= 0.75f && x < 0.89f) continue;
        const int step = static_cast<int>((x - 0.45f) / 0.30f) + 1;
        pts.emplace_back(x, y, 0.14f * static_cast<float>(step));
      } else {
        pts.emplace_back(x, y, 0.0f);
      }
    }
  }

  map.update_points(pts, 0.0f, 0.0f, 0.56f);

  int stair_cells = 0;
  int false_obs_on_stairs = 0;
  int wall_obs = 0;

  for (int gx = 0; gx < map.grid_size(); ++gx) {
    for (int gy = 0; gy < map.grid_size(); ++gy) {
      const Eigen::Vector2f wxy = map.grid_to_world(gx, gy);
      const CellClass cls = map.class_at(gx, gy);
      if (wxy.x() >= 0.45f && wxy.x() <= 2.55f && std::abs(wxy.y()) <= 1.0f) {
        if (cls == CellClass::Stair) ++stair_cells;
        if (cls == CellClass::Obstacle) ++false_obs_on_stairs;
      }
      if (std::abs(wxy.y()) >= 1.25f && cls == CellClass::Obstacle) {
        ++wall_obs;
      }
    }
  }

  EXPECT_EQ(false_obs_on_stairs, 0);
  EXPECT_GT(stair_cells, 0);
  EXPECT_GT(wall_obs, 0);
}
