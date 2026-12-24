#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "elevation_map_cpp/rolling_elevation_map.hpp"

using elevation_map::CellClass;
using elevation_map::EgoGridConfig;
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

TEST(RollingElevationMapTest, EgoGridYawAlignedChannelsMatchHlcContract) {
  RollingElevationMap map(47, 0.15f, 3);
  std::vector<Eigen::Vector3f> pts;

  // Flat floor everywhere in [-2.6, +2.6], stair ahead (+X in [0.90, 1.50]), wall on left (+Y >= 1.50)
  for (float x = -2.6f; x <= 2.6f; x += 0.05f) {
    for (float y = -2.6f; y <= 2.6f; y += 0.05f) {
      float z = 0.0f;
      if (y >= 1.50f && std::abs(x) <= 1.2f) {
        z = 1.10f;  // Tall wall on world +Y
      } else if (x >= 0.90f && x < 1.20f && std::abs(y) < 0.7f) {
        z = 0.14f;  // Step 1 on world +X
      } else if (x >= 1.20f && x < 1.50f && std::abs(y) < 0.7f) {
        z = 0.28f;  // Step 2 on world +X
      }
      pts.emplace_back(x, y, z);
    }
  }

  map.update_points(pts, 0.0f, 0.0f, 0.56f);

  const EgoGridConfig cfg;
  const int sz = cfg.size;
  const size_t plane = static_cast<size_t>(sz * sz);

  auto at = [sz, plane](const std::vector<float>& g, int c, int ix, int iy) {
    return g[static_cast<size_t>(c) * plane + static_cast<size_t>(ix * sz + iy)];
  };

  // Yaw = 0: stair is ahead (ix=23 -> +1.05 m, iy=16 -> 0 m), wall is left (ix=16, iy=27 -> +1.65 m)
  const std::vector<float> g0 = map.extract_ego_grid(0.0f, 0.0f, 0.56f, 0.0f, cfg);
  ASSERT_EQ(g0.size(), 3u * plane);
  EXPECT_NEAR(at(g0, 0, 16, 16), 0.0f, 1e-2f);
  EXPECT_FLOAT_EQ(at(g0, 1, 16, 16), 0.0f);
  EXPECT_FLOAT_EQ(at(g0, 2, 16, 16), 0.0f);

  EXPECT_GT(at(g0, 0, 23, 16), 0.05f);   // Stair riser elevation > 0
  EXPECT_FLOAT_EQ(at(g0, 1, 23, 16), 1.0f);  // Stair mask = 1
  EXPECT_FLOAT_EQ(at(g0, 2, 23, 16), 0.0f);  // NOT an obstacle

  EXPECT_FLOAT_EQ(at(g0, 2, 16, 27), 1.0f);  // Wall on left = Obstacle

  // Yaw = +pi/2: robot faces world +Y, so wall is now AHEAD (ix=27, iy=16) and stair is RIGHT (ix=16, iy=9)
  const float half_pi = 1.5707963f;
  const std::vector<float> g90 = map.extract_ego_grid(0.0f, 0.0f, 0.56f, half_pi, cfg);
  EXPECT_FLOAT_EQ(at(g90, 2, 27, 16), 1.0f);  // Wall rotated to front
  EXPECT_FLOAT_EQ(at(g90, 1, 16, 9), 1.0f);   // Stair rotated to right

  // Unobserved corner beyond +2.6 m (e.g., (2.4, 2.4) if outside filled region -> Ch2=0.5)
  const std::vector<float> g_far = map.extract_ego_grid(3.0f, 3.0f, 0.56f, 0.0f, cfg);
  EXPECT_FLOAT_EQ(at(g_far, 2, 32, 32), 0.5f);
}

TEST(RollingElevationMapTest, SmallCubeAndLoftLedgeMarkedObstacle) {
  RollingElevationMap map(47, 0.15f, 3);
  std::vector<Eigen::Vector3f> pts;

  for (float x = -1.5f; x <= 2.5f; x += 0.05f) {
    for (float y = -2.0f; y <= 2.0f; y += 0.05f) {
      float z = 0.0f;
      // Small blue cube matching obj_backpack (0.32 x 0.44 x 0.44 m)
      if (x >= 1.00f && x <= 1.32f && y >= -0.22f && y <= 0.22f) {
        z = 0.44f;
      // Sheer 0.36 m loft side ledge (no ramp)
      } else if (x >= 0.80f && x <= 1.80f && y >= 0.80f && y <= 1.80f) {
        z = 0.36f;
      // Adjacent climbable 0.14 m stair step
      } else if (x >= 0.80f && x <= 1.10f && y >= -1.50f && y <= -0.70f) {
        z = 0.14f;
      }
      pts.emplace_back(x, y, z);
    }
  }

  map.update_points(pts, 0.0f, 0.0f, 0.56f);

  int cube_obs = 0;
  int ledge_obs = 0;
  int stair_ok = 0;
  int stair_false_obs = 0;
  for (int gx = 0; gx < map.grid_size(); ++gx) {
    for (int gy = 0; gy < map.grid_size(); ++gy) {
      const Eigen::Vector2f wxy = map.grid_to_world(gx, gy);
      const CellClass cls = map.class_at(gx, gy);
      if (wxy.x() >= 1.00f && wxy.x() <= 1.32f && wxy.y() >= -0.22f && wxy.y() <= 0.22f &&
          cls == CellClass::Obstacle) {
        ++cube_obs;
      }
      if (wxy.x() >= 0.80f && wxy.x() <= 1.80f && wxy.y() >= 0.80f && wxy.y() <= 1.80f &&
          cls == CellClass::Obstacle) {
        ++ledge_obs;
      }
      if (wxy.x() >= 0.80f && wxy.x() <= 1.10f && wxy.y() >= -1.50f && wxy.y() <= -0.70f) {
        if (cls == CellClass::Stair) ++stair_ok;
        if (cls == CellClass::Obstacle) ++stair_false_obs;
      }
    }
  }

  EXPECT_GT(cube_obs, 0);
  EXPECT_GT(ledge_obs, 0);
  EXPECT_GT(stair_ok, 0);
  EXPECT_EQ(stair_false_obs, 0);
}
