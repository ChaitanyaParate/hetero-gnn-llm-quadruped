#pragma once

#include <onnxruntime_cxx_api.h>

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "morpho_graph_cpp/graph_builder.hpp"

namespace rl_policy {

struct PolicyConfig {
  int history_len = 3;
  int terrain_dim = 63;
  float action_scale = 0.5f;
  float action_clip = 2.5f;
  float action_filter_alpha = 0.6f;
};

class OnnxPolicyRunner {
 public:
  explicit OnnxPolicyRunner(const std::string& onnx_path, int intra_op_threads = 1);

  std::vector<float> infer(const morpho_graph::GraphSpec& graph,
                           morpho_graph::ActorInputBuffers& buffers,
                           const std::vector<float>& frames_flat,
                           const std::array<float, 3>& cmd,
                           const std::vector<float>& terrain_scan);

 private:
  Ort::Env env_;
  std::unique_ptr<Ort::Session> session_;
  Ort::MemoryInfo mem_info_;
};

}  // namespace rl_policy
