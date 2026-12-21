#pragma once

#include <Eigen/Core>
#include <array>
#include <vector>
#include <cstdint>
#include <string>

namespace morpho_graph {

    struct GraphSpec{
        int num_joints = 0;
        int num_nodes = 0;

        std::vector<std::string> joint_names;
        std::vector<float> q_nom;
        std::vector<int> joint_roles;
        std::vector<float> joint_static_feats;
        std::vector<uint8_t> adj_mask;
        std::vector<float> edge_attr;
    };

    struct ActorInputBuffers {
        int num_joints = 0;
        int history_len = 3;
        int terrain_dim = 63;

        std::vector<float> h_base;
        std::vector<float>h_terrain;
        std::vector<float>h_joints;

        void resize(int j, int hist = 3, int terr = 63);

        void fill(const GraphSpec& graph,
            const std::vector<float>& frames_flat,
            const std::array<float, 3>& cmd,
            const std::vector<float>& terrain_scan);

    };

    class MjcfGraphBuilder {

        public:
        static GraphSpec from_mjcf(const std::string& xml_path,
                                   const std::string& keyframe_name = "standing");
        
        static GraphSpec from_meta_json(const std::string& meta_json_path);

        static GraphSpec make_synthetic_hexapod();

        static GraphSpec assemble(const std::vector<std::string>& joint_names,
                            const std::vector<Eigen::Vector3d>& pos_rel,
                            const std::vector<Eigen::Vector3d>& axis_b,
                            const std::vector<double>& q_nom,
                            const std::vector<int>& parent_node,
                            const std::vector<int>& tree_depth,
                            const std::vector<double>& body_mass,
                            const std::vector<double>& torque_limit);
    };
}
