#include "rl_policy_cpp/onnx_policy_runner.hpp"

#include <cstdint>
#include <stdexcept>

namespace rl_policy {

OnnxPolicyRunner::OnnxPolicyRunner(const std::string& onnx_path, int intra_op_threads)
    : env_(ORT_LOGGING_LEVEL_WARNING, "rl_policy_cpp"),
      mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
  Ort::SessionOptions opts;
  opts.SetIntraOpNumThreads(intra_op_threads > 0 ? intra_op_threads : 1);
  opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  session_ = std::make_unique<Ort::Session>(env_, onnx_path.c_str(), opts);
}

std::vector<float> OnnxPolicyRunner::infer(const morpho_graph::GraphSpec& graph,
                                           morpho_graph::ActorInputBuffers& buffers,
                                           const std::vector<float>& frames_flat,
                                           const std::array<float, 3>& cmd,
                                           const std::vector<float>& terrain_scan) {
  // Zero-allocation fill into pre-resized flat buffers matching policy.onnx layout
  buffers.fill(graph, frames_flat, cmd, terrain_scan);

  const int64_t J = static_cast<int64_t>(graph.num_joints);
  const int64_t N = static_cast<int64_t>(graph.num_nodes);
  const int64_t base_dim = static_cast<int64_t>(buffers.h_base.size());
  const int64_t terr_dim = static_cast<int64_t>(buffers.h_terrain.size());
  const int64_t j_feat_dim = static_cast<int64_t>(buffers.history_len * 3 + 12 + 9);

  const std::array<int64_t, 1> base_shape = {base_dim};
  const std::array<int64_t, 1> terr_shape = {terr_dim};
  const std::array<int64_t, 2> jnt_shape = {J, j_feat_dim};
  const std::array<int64_t, 2> adj_shape = {N, N};
  const std::array<int64_t, 3> edge_shape = {N, N, 6};

  // Zero-copy uint8_t -> bool* handoff (safe because GraphSpec avoids std::vector<bool>)
  auto* adj_ptr = const_cast<bool*>(reinterpret_cast<const bool*>(graph.adj_mask.data()));
  auto* edge_ptr = const_cast<float*>(graph.edge_attr.data());

  std::array<Ort::Value, 5> inputs = {
      Ort::Value::CreateTensor<float>(
          mem_info_, buffers.h_base.data(), buffers.h_base.size(),
          base_shape.data(), base_shape.size()),
      Ort::Value::CreateTensor<float>(
          mem_info_, buffers.h_terrain.data(), buffers.h_terrain.size(),
          terr_shape.data(), terr_shape.size()),
      Ort::Value::CreateTensor<float>(
          mem_info_, buffers.h_joints.data(), buffers.h_joints.size(),
          jnt_shape.data(), jnt_shape.size()),
      Ort::Value::CreateTensor<bool>(
          mem_info_, adj_ptr, graph.adj_mask.size(),
          adj_shape.data(), adj_shape.size()),
      Ort::Value::CreateTensor<float>(
          mem_info_, edge_ptr, graph.edge_attr.size(),
          edge_shape.data(), edge_shape.size()),
  };

  static constexpr const char* kInputNames[5] = {
      "h_base", "h_terrain", "h_joints", "adj_mask", "edge_attr"};
  static constexpr const char* kOutputNames[1] = {"action_mean"};

  auto outputs = session_->Run(
      Ort::RunOptions{nullptr},
      kInputNames,
      inputs.data(),
      inputs.size(),
      kOutputNames,
      1);

  if (outputs.empty() || !outputs[0].IsTensor()) {
    throw std::runtime_error("ONNX inference returned invalid action_mean tensor");
  }

  const float* out_ptr = outputs[0].GetTensorData<float>();
  return std::vector<float>(out_ptr, out_ptr + graph.num_joints);
}

}  // namespace rl_policy
