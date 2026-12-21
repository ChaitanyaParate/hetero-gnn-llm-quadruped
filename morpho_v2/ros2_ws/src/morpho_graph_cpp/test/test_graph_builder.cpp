#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "morpho_graph_cpp/graph_builder.hpp"

using morpho_graph::ActorInputBuffers;
using morpho_graph::GraphSpec;
using morpho_graph::MjcfGraphBuilder;

namespace {

std::string repo_path(const std::string& rel) {
  return std::string(MORPHO_REPO_ROOT) + "/" + rel;
}

}  // namespace

TEST(GraphBuilderTest, AnymalMjcfMatchesPolicyMetaJson) {
  const GraphSpec xml_spec = MjcfGraphBuilder::from_mjcf(
      repo_path("morpho_v2/assets/anybotics_anymal_c/anymal_c_v2.xml"));
  const GraphSpec ref_spec = MjcfGraphBuilder::from_meta_json(
      repo_path("morpho_v2/exported/policy_meta.json"));

  ASSERT_EQ(xml_spec.num_joints, 12);
  ASSERT_EQ(xml_spec.num_nodes, 13);
  EXPECT_EQ(xml_spec.joint_names, ref_spec.joint_names);
  EXPECT_EQ(xml_spec.joint_roles, ref_spec.joint_roles);
  EXPECT_EQ(xml_spec.adj_mask, ref_spec.adj_mask);

  ASSERT_EQ(xml_spec.q_nom.size(), ref_spec.q_nom.size());
  for (size_t i = 0; i < ref_spec.q_nom.size(); ++i) {
    EXPECT_NEAR(xml_spec.q_nom[i], ref_spec.q_nom[i], 1e-5f);
  }

  ASSERT_EQ(xml_spec.joint_static_feats.size(), ref_spec.joint_static_feats.size());
  for (size_t i = 0; i < ref_spec.joint_static_feats.size(); ++i) {
    EXPECT_NEAR(xml_spec.joint_static_feats[i], ref_spec.joint_static_feats[i], 1e-5f)
        << "joint_static_feats mismatch at flat index " << i;
  }

  ASSERT_EQ(xml_spec.edge_attr.size(), ref_spec.edge_attr.size());
  for (size_t i = 0; i < ref_spec.edge_attr.size(); ++i) {
    EXPECT_NEAR(xml_spec.edge_attr[i], ref_spec.edge_attr[i], 1e-5f)
        << "edge_attr mismatch at flat index " << i;
  }
}

TEST(GraphBuilderTest, ApartmentIncludeXmlMatchesAnymal) {
  const GraphSpec apt_spec = MjcfGraphBuilder::from_mjcf(
      repo_path("morpho_v2/assets/anybotics_anymal_c/demo_apartment.xml"));
  const GraphSpec ref_spec = MjcfGraphBuilder::from_meta_json(
      repo_path("morpho_v2/exported/policy_meta.json"));

  ASSERT_EQ(apt_spec.num_joints, 12);
  EXPECT_EQ(apt_spec.adj_mask, ref_spec.adj_mask);
  for (size_t i = 0; i < ref_spec.joint_static_feats.size(); ++i) {
    EXPECT_NEAR(apt_spec.joint_static_feats[i], ref_spec.joint_static_feats[i], 1e-5f);
  }
  for (size_t i = 0; i < ref_spec.edge_attr.size(); ++i) {
    EXPECT_NEAR(apt_spec.edge_attr[i], ref_spec.edge_attr[i], 1e-5f);
  }
}

TEST(GraphBuilderTest, SyntheticHexapodTopology) {
  const GraphSpec hex = MjcfGraphBuilder::make_synthetic_hexapod();
  ASSERT_EQ(hex.num_joints, 18);
  ASSERT_EQ(hex.num_nodes, 19);
  EXPECT_EQ(hex.joint_static_feats.size(), 18u * 12u);
  EXPECT_EQ(hex.adj_mask.size(), 19u * 19u);
  EXPECT_EQ(hex.edge_attr.size(), 19u * 19u * 6u);

  const int N = hex.num_nodes;
  for (int leg = 0; leg < 6; ++leg) {
    const int haa = 1 + leg * 3;
    const int hfe = haa + 1;
    const int kfe = haa + 2;
    EXPECT_EQ(hex.joint_roles[leg * 3 + 0], 0);
    EXPECT_EQ(hex.joint_roles[leg * 3 + 1], 1);
    EXPECT_EQ(hex.joint_roles[leg * 3 + 2], 2);
    // Tree edges: base <-> HAA <-> HFE <-> KFE
    EXPECT_EQ(hex.adj_mask[0 * N + haa], 1u);
    EXPECT_EQ(hex.adj_mask[haa * N + hfe], 1u);
    EXPECT_EQ(hex.adj_mask[hfe * N + kfe], 1u);
    // Non-adjacent joints on same leg (HAA -> KFE) are NOT connected
    EXPECT_EQ(hex.adj_mask[haa * N + kfe], 0u);
  }
}

TEST(GraphBuilderTest, ActorInputBuffersZeroAllocLayout) {
  const GraphSpec spec = MjcfGraphBuilder::from_mjcf(
      repo_path("morpho_v2/assets/anybotics_anymal_c/anymal_c_v2.xml"));

  ActorInputBuffers buf;
  buf.resize(spec.num_joints, 3, 63);

  const float* base_ptr = buf.h_base.data();
  const float* terr_ptr = buf.h_terrain.data();
  const float* jnt_ptr = buf.h_joints.data();

  const int frame_stride = 6 + 3 * spec.num_joints;  // 42
  std::vector<float> frames(3 * frame_stride, 0.0f);
  frames[0] = 0.25f;                    // newest omega_x
  frames[6 + 2] = -0.15f;               // newest q_off[joint 2]
  frames[frame_stride + 6 + 12 + 2] = 1.5f;  // t=1 q_dot[joint 2]

  const std::array<float, 3> cmd = {0.8f, -0.2f, 0.4f};
  std::vector<float> terrain(63, 0.12f);

  buf.fill(spec, frames, cmd, terrain);

  // Verify zero heap reallocation after resize()
  EXPECT_EQ(buf.h_base.data(), base_ptr);
  EXPECT_EQ(buf.h_terrain.data(), terr_ptr);
  EXPECT_EQ(buf.h_joints.data(), jnt_ptr);

  // Verify exact tensor slices
  EXPECT_FLOAT_EQ(buf.h_base[0], 0.25f);
  EXPECT_FLOAT_EQ(buf.h_base[18], 0.8f);
  EXPECT_FLOAT_EQ(buf.h_base[19], -0.2f);
  EXPECT_FLOAT_EQ(buf.h_base[20], 0.4f);
  EXPECT_FLOAT_EQ(buf.h_terrain[0], 0.12f);

  const int j2 = 2 * 30;
  EXPECT_FLOAT_EQ(buf.h_joints[j2 + 0], -0.15f);  // t=0 q_off
  EXPECT_FLOAT_EQ(buf.h_joints[j2 + 4], 1.5f);    // t=1 q_dot
  EXPECT_FLOAT_EQ(buf.h_joints[j2 + 9], spec.joint_static_feats[2 * 12]);
  EXPECT_FLOAT_EQ(buf.h_joints[j2 + 21], 0.25f);  // global_ctx omega_x
  EXPECT_FLOAT_EQ(buf.h_joints[j2 + 27], 0.8f);   // global_ctx cmd_vx
}