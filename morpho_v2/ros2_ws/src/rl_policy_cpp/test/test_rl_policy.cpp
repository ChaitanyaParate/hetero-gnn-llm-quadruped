#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "morpho_graph_cpp/graph_builder.hpp"
#include "rl_policy_cpp/onnx_policy_runner.hpp"

using morpho_graph::ActorInputBuffers;
using morpho_graph::GraphSpec;
using morpho_graph::MjcfGraphBuilder;
using rl_policy::OnnxPolicyRunner;

namespace {

std::string repo_path(const std::string& rel) {
  return std::string(MORPHO_REPO_ROOT) + "/" + rel;
}

}  // namespace

TEST(RlPolicyTest, AnymalCpuInferenceAndLatency) {
  const GraphSpec spec = MjcfGraphBuilder::from_mjcf(
      repo_path("morpho_v2/assets/anybotics_anymal_c/anymal_c_v2.xml"));
  OnnxPolicyRunner runner(repo_path("morpho_v2/exported/policy.onnx"), 1);

  ActorInputBuffers buf;
  buf.resize(spec.num_joints, 3, 63);

  const int frame_stride = 6 + 3 * spec.num_joints;
  std::vector<float> frames(static_cast<size_t>(3 * frame_stride), 0.0f);
  for (int t = 0; t < 3; ++t) {
    frames[static_cast<size_t>(t * frame_stride + 2)] = -1.0f;  // upright g_b = (0, 0, -1)
  }
  const std::array<float, 3> cmd = {0.6f, 0.0f, 0.0f};
  const std::vector<float> terrain(63, 0.0f);

  // Warmup
  const std::vector<float> warm = runner.infer(spec, buf, frames, cmd, terrain);
  ASSERT_EQ(warm.size(), 12u);

  const int iters = 100;
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<float> action;
  for (int i = 0; i < iters; ++i) {
    action = runner.infer(spec, buf, frames, cmd, terrain);
  }
  const double total_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  const double avg_ms = total_ms / static_cast<double>(iters);

  std::cout << "[ORT C++ Benchmark] ANYmal-C (J=12) avg latency = "
            << avg_ms << " ms/step (" << (1000.0 / avg_ms) << " Hz)\n";

  for (float a : action) {
    EXPECT_TRUE(std::isfinite(a));
    EXPECT_LT(std::abs(a), 10.0f);
  }
  EXPECT_LT(avg_ms, 5.0);
}

TEST(RlPolicyTest, ZeroShotHexapodDynamicGraph) {
  const GraphSpec hex = MjcfGraphBuilder::make_synthetic_hexapod();
  OnnxPolicyRunner runner(repo_path("morpho_v2/exported/policy.onnx"), 1);

  ActorInputBuffers buf;
  buf.resize(hex.num_joints, 3, 63);

  const int frame_stride = 6 + 3 * hex.num_joints;
  std::vector<float> frames(static_cast<size_t>(3 * frame_stride), 0.0f);
  for (int t = 0; t < 3; ++t) {
    frames[static_cast<size_t>(t * frame_stride + 2)] = -1.0f;
  }
  const std::array<float, 3> cmd = {0.5f, 0.0f, 0.0f};
  const std::vector<float> terrain(63, 0.0f);

  const std::vector<float> action = runner.infer(hex, buf, frames, cmd, terrain);
  ASSERT_EQ(action.size(), 18u);
  for (float a : action) {
    EXPECT_TRUE(std::isfinite(a));
    EXPECT_LT(std::abs(a), 10.0f);
  }
}
