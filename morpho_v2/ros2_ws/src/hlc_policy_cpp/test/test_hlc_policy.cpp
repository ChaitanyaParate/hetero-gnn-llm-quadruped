#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

#include "hlc_policy_cpp/hlc_onnx_runner.hpp"

using hlc_policy::HlcIntent;
using hlc_policy::HlcOnnxRunner;
using hlc_policy::HlcOutput;
using hlc_policy::IntentMode;
using hlc_policy::kEgoPlaneSize;
using hlc_policy::kEgoSize;
using hlc_policy::kEgoTotalSize;
using hlc_policy::kNumPolarRays;
using hlc_policy::kPolarMaxRange;
using hlc_policy::kProprioDim;

TEST(HlcPolicyTest, IntentJsonParsingAllModes) {
  HlcIntent intent;

  EXPECT_TRUE(HlcIntent::parse_intent_json("EXPLORE", intent));
  EXPECT_EQ(intent.mode, IntentMode::Explore);
  auto v_exp = intent.to_vector();
  EXPECT_FLOAT_EQ(v_exp[4], 1.0f);
  EXPECT_FLOAT_EQ(v_exp[8], 0.85f);

  EXPECT_TRUE(HlcIntent::parse_intent_json("STOP", intent));
  EXPECT_EQ(intent.mode, IntentMode::Stop);
  auto v_stop = intent.to_vector();
  EXPECT_FLOAT_EQ(v_stop[0], 1.0f);
  EXPECT_FLOAT_EQ(v_stop[8], 0.0f);

  EXPECT_TRUE(HlcIntent::parse_intent_json(
      R"({"mode":"MOVE_DIR","dx":0.0,"dy":2.0,"speed":0.7})", intent));
  EXPECT_EQ(intent.mode, IntentMode::MoveDir);
  auto v_move = intent.to_vector();
  EXPECT_FLOAT_EQ(v_move[1], 1.0f);
  EXPECT_NEAR(v_move[5], 0.0f, 1e-5f);
  EXPECT_NEAR(v_move[6], 1.0f, 1e-5f);
  EXPECT_NEAR(v_move[8], 0.7f, 1e-5f);

  EXPECT_TRUE(HlcIntent::parse_intent_json(
      R"({"mode":"TURN","turn":-0.9,"speed_scale":0.8})", intent));
  EXPECT_EQ(intent.mode, IntentMode::Turn);
  auto v_turn = intent.to_vector();
  EXPECT_FLOAT_EQ(v_turn[2], 1.0f);
  EXPECT_NEAR(v_turn[7], -0.9f, 1e-5f);
  EXPECT_NEAR(v_turn[8], 0.8f, 1e-5f);

  EXPECT_TRUE(HlcIntent::parse_intent_json(R"({"mode":"CLIMB_STAIRS","speed":0.9})", intent));
  EXPECT_EQ(intent.mode, IntentMode::ClimbStairs);
  EXPECT_FLOAT_EQ(intent.to_vector()[3], 1.0f);

  EXPECT_FALSE(HlcIntent::parse_intent_json(R"({"mode":"INVALID_MODE"})", intent));
}

TEST(HlcPolicyTest, PolarRaysStairImmuneAndWallAware) {
  std::vector<float> ego(kEgoTotalSize, 0.0f);
  const size_t stair_off = static_cast<size_t>(kEgoPlaneSize);
  const size_t obs_off = static_cast<size_t>(2 * kEgoPlaneSize);

  // Ahead cell (ix=24 -> +1.20 m, iy=16 -> 0 m) is classified STAIR
  const size_t stair_cell = static_cast<size_t>(24 * kEgoSize + 16);
  ego[stair_off + stair_cell] = 1.0f;
  ego[obs_off + stair_cell] = 0.0f;

  // Left cell (ix=16, iy=26 -> +1.50 m) is classified OBSTACLE
  const size_t obs_cell = static_cast<size_t>(16 * kEgoSize + 26);
  ego[obs_off + obs_cell] = 1.0f;

  // 3D LiDAR points:
  //   - Fake torso-height point inside stair cell (should be SKIPPED!)
  //   - Real torso-height wall hit on right (y=-1.35, bin 27) over a Flat ego cell (MUST be kept!)
  //   - Distant wall at x=-4.0 m (rear ray bin 18, outside ego grid -> HIT at 4.0/6.0)
  std::vector<Eigen::Vector3f> pts;
  pts.emplace_back(1.20f, 0.0f, 0.60f);
  pts.emplace_back(0.0f, -1.35f, 0.70f);
  pts.emplace_back(-4.0f, 0.0f, 0.90f);

  const auto rays = hlc_policy::compute_polar_rays(ego, pts, 0.35f, 1.50f);
  EXPECT_FLOAT_EQ(rays[0], 1.0f);                            // Front clear (stair ignored!)
  EXPECT_NEAR(rays[9], 1.50f / kPolarMaxRange, 0.03f);       // Left wall from ego grid
  EXPECT_NEAR(rays[27], 1.35f / kPolarMaxRange, 0.03f);      // Right wall kept even over Flat cell!
  EXPECT_NEAR(rays[18], 4.00f / kPolarMaxRange, 0.03f);      // Rear wall from 3D LiDAR
}

TEST(HlcPolicyTest, OnnxInferenceModesAndLatency) {
  const std::string onnx_path =
      std::string(MORPHO_REPO_ROOT) + "/morpho_v2/exported/high_level_hlc.onnx";
  HlcOnnxRunner runner(onnx_path, 1);

  std::vector<float> ego_clear(kEgoTotalSize, 0.0f);
  std::array<float, kNumPolarRays> rays_clear{};
  rays_clear.fill(1.0f);
  std::array<float, kProprioDim> prop_zero{};

  // 1. STOP mode keeps velocity near zero
  runner.reset_hidden();
  HlcIntent stop_intent;
  stop_intent.mode = IntentMode::Stop;
  HlcOutput out_stop;
  for (int i = 0; i < 5; ++i) {
    out_stop = runner.infer(ego_clear, rays_clear, prop_zero, stop_intent);
  }
  EXPECT_LT(std::hypot(out_stop.cmd_vel[0], out_stop.cmd_vel[1]), 0.25f);
  EXPECT_GT(out_stop.affordances[0], 0.7f);  // front clear

  // 2. MOVE_DIR (+X) clear commands strong forward velocity
  runner.reset_hidden();
  HlcIntent move_intent;
  move_intent.mode = IntentMode::MoveDir;
  move_intent.des_dx = 1.0f;
  move_intent.des_dy = 0.0f;
  move_intent.speed_scale = 0.85f;
  HlcOutput out_move;
  for (int i = 0; i < 5; ++i) {
    out_move = runner.infer(ego_clear, rays_clear, prop_zero, move_intent);
  }
  EXPECT_GT(out_move.cmd_vel[0], 0.35f);
  EXPECT_LE(out_move.cmd_vel[0], 0.851f);
  EXPECT_GE(out_move.cmd_vel[0], -0.451f);

  // 3. TURN (+1.0) commands positive yaw rate
  runner.reset_hidden();
  HlcIntent turn_intent;
  turn_intent.mode = IntentMode::Turn;
  turn_intent.des_turn = 1.0f;
  turn_intent.speed_scale = 0.85f;
  HlcOutput out_turn;
  for (int i = 0; i < 5; ++i) {
    out_turn = runner.infer(ego_clear, rays_clear, prop_zero, turn_intent);
  }
  EXPECT_GT(out_turn.cmd_vel[2], 0.35f);

  // 4. Close front wall (0.45 m) with realistic wall height (Ch0), obstacle face (Ch2),
  //    behind-wall shadow (0.5), and cosine-projected polar rays flips clear_F low
  std::vector<float> ego_wall(kEgoTotalSize, 0.0f);
  const size_t obs_off = static_cast<size_t>(2 * kEgoPlaneSize);
  for (int ix = 19; ix < kEgoSize; ++ix) {
    for (int iy = 6; iy <= 26; ++iy) {
      const size_t cell = static_cast<size_t>(ix * kEgoSize + iy);
      if (ix < 22) {
        ego_wall[cell] = 1.0f;            // Wall height in Ch0
        ego_wall[obs_off + cell] = 1.0f;  // Obstacle face in Ch2
      } else {
        ego_wall[obs_off + cell] = 0.5f;  // LiDAR shadow behind wall
      }
    }
  }
  std::array<float, kNumPolarRays> rays_wall = rays_clear;
  for (int i = 0; i < kNumPolarRays; ++i) {
    const float ang = static_cast<float>(i) * (2.0f * 3.14159265f / static_cast<float>(kNumPolarRays));
    const float cx = std::cos(ang);
    if (cx > 0.25f) {
      rays_wall[static_cast<size_t>(i)] = std::min(1.0f, (0.45f / cx) / kPolarMaxRange);
    }
  }
  runner.reset_hidden();
  HlcOutput out_wall;
  for (int i = 0; i < 3; ++i) {
    out_wall = runner.infer(ego_wall, rays_wall, prop_zero, move_intent);
  }
  EXPECT_LT(out_wall.affordances[0], 0.5f);  // front NOT clear
  const std::string json = out_wall.to_affordance_json(move_intent);
  EXPECT_NE(json.find("\"clear\""), std::string::npos);
  EXPECT_NE(json.find("\"summary\""), std::string::npos);

  // 5. Latency check (100 single-threaded CPU ORT steps)
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 100; ++i) {
    (void)runner.infer(ego_clear, rays_clear, prop_zero, move_intent);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double avg_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count() / 100.0;
  EXPECT_LT(avg_ms, 2.0);
}

TEST(HlcPolicyTest, SafetyFilterClampsStairStrafeFrontWallAndSlew) {
  std::vector<float> ego_flat(kEgoTotalSize, 0.0f);
  std::vector<float> ego_stair = ego_flat;
  const size_t stair_off = static_cast<size_t>(kEgoPlaneSize);
  ego_stair[stair_off + static_cast<size_t>(16 * kEgoSize + 16)] = 1.0f;
  ego_stair[stair_off + static_cast<size_t>(17 * kEgoSize + 16)] = 1.0f;

  std::array<float, kNumPolarRays> rays_clear{};
  rays_clear.fill(1.0f);

  // 1. Stair-tread governor clamps violent lateral/yaw + couples forward speed with yaw
  bool on_stair = false;
  const auto stair_cmd = hlc_policy::apply_safety_filter(
      {0.80f, 0.40f, 0.85f},
      {0.40f, 0.0f, 0.0f},
      ego_stair,
      rays_clear,
      0.0f,
      0.0f,
      hlc_policy::SafetyFilterConfig{},
      &on_stair);
  EXPECT_TRUE(on_stair);
  EXPECT_LE(stair_cmd[1], 0.15f + 1e-5f);
  EXPECT_LE(stair_cmd[2], 0.45f + 1e-5f);  // Slew-limited from 0.0 -> +0.45
  EXPECT_LT(stair_cmd[0], 0.58f);

  // 2. Narrow front-cone collision shield zeroes forward vx at 0.30 m while allowing turn & reverse
  std::array<float, kNumPolarRays> rays_wall = rays_clear;
  rays_wall[0] = 0.30f / kPolarMaxRange;
  const auto blk_fwd = hlc_policy::apply_safety_filter(
      {0.75f, 0.0f, 0.40f},
      {0.0f, 0.0f, 0.0f},
      ego_flat,
      rays_wall,
      0.0f,
      0.0f);
  EXPECT_FLOAT_EQ(blk_fwd[0], 0.0f);
  EXPECT_NEAR(blk_fwd[2], 0.40f, 1e-5f);

  // Tight doorway walls at +/-20 deg (bins 2 and 34, 0.40 m away) do NOT brake forward vx
  std::array<float, kNumPolarRays> rays_door = rays_clear;
  rays_door[2] = 0.40f / kPolarMaxRange;
  rays_door[34] = 0.40f / kPolarMaxRange;
  const auto door_fwd = hlc_policy::apply_safety_filter(
      {0.35f, 0.0f, 0.0f},
      {0.35f, 0.0f, 0.0f},
      ego_flat,
      rays_door,
      0.0f,
      0.0f);
  EXPECT_NEAR(door_fwd[0], 0.35f, 1e-5f);

  // Passive side-flank collision shield zeroes positive vy into a left box (0.30 m)
  // while keeping forward vx intact.
  std::array<float, kNumPolarRays> rays_left = rays_clear;
  rays_left[9] = 0.30f / kPolarMaxRange;
  const auto left_scrape = hlc_policy::apply_safety_filter(
      {0.50f, 0.25f, 0.0f},
      {0.50f, 0.0f, 0.0f},
      ego_flat,
      rays_left,
      0.0f,
      0.0f);
  EXPECT_NEAR(left_scrape[0], 0.50f, 1e-5f);
  EXPECT_FLOAT_EQ(left_scrape[1], 0.0f);

  const auto blk_rev = hlc_policy::apply_safety_filter(
      {-0.30f, 0.0f, -0.40f},
      {0.0f, 0.0f, 0.0f},
      ego_flat,
      rays_wall,
      0.0f,
      0.0f);
  EXPECT_NEAR(blk_rev[0], -0.30f, 1e-5f);
  EXPECT_NEAR(blk_rev[2], -0.40f, 1e-5f);

  // 3. Slew-rate limiter prevents single-tick whip reversals
  const auto slew_cmd = hlc_policy::apply_safety_filter(
      {-0.40f, -0.40f, -0.80f},
      {0.60f, 0.20f, 0.50f},
      ego_flat,
      rays_clear,
      0.0f,
      0.0f);
  EXPECT_NEAR(slew_cmd[0], 0.25f, 1e-5f);   // 0.60 - 0.35
  EXPECT_NEAR(slew_cmd[1], -0.02f, 1e-5f);  // 0.20 - 0.22
  EXPECT_NEAR(slew_cmd[2], 0.05f, 1e-5f);   // 0.50 - 0.45
}
