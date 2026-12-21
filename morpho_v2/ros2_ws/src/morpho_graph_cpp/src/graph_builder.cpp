#include "morpho_graph_cpp/graph_builder.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <tinyxml2.h>
#include <unordered_map>
#include <memory>

namespace morpho_graph {

void ActorInputBuffers::resize(int j, int hist, int terr) {
  num_joints = j;
  history_len = hist;
  terrain_dim = terr;
  h_base.assign(static_cast<size_t>(hist * 6 + 3), 0.0f);
  h_terrain.assign(static_cast<size_t>(terr), 0.0f);
  h_joints.assign(static_cast<size_t>(j * (hist * 3 + 12 + 9)), 0.0f);
}

void ActorInputBuffers::fill(const GraphSpec& graph,
                             const std::vector<float>& frames_flat,
                             const std::array<float, 3>& cmd,
                             const std::vector<float>& terrain_scan) {
  const int J = graph.num_joints;
  if (num_joints != J || static_cast<int>(h_terrain.size()) != terrain_dim) {
    resize(J, history_len, terrain_dim);
  }

  const int frame_stride = 6 + 3 * J;
  if (static_cast<int>(frames_flat.size()) != history_len * frame_stride) {
    throw std::invalid_argument("frames_flat size mismatch");
  }
  if (static_cast<int>(terrain_scan.size()) != terrain_dim) {
    throw std::invalid_argument("terrain_scan size mismatch");
  }

  // 1. h_base: [frames[0..H-1, 0:6], cmd[0:3]]
  for (int t = 0; t < history_len; ++t) {
    const float* src = frames_flat.data() + t * frame_stride;
    std::copy(src, src + 6, h_base.data() + t * 6);
  }
  std::copy(cmd.begin(), cmd.end(), h_base.data() + history_len * 6);

  // 2. h_terrain: yaw-aligned 9x7 elevation scan
  std::copy(terrain_scan.begin(), terrain_scan.end(), h_terrain.data());

  // 3. h_joints: per joint j -> [q_off/q_dot/act x H (9), static (12), global_ctx (9)]
  const int j_stride = history_len * 3 + 12 + 9;
  for (int j = 0; j < J; ++j) {
    float* dst = h_joints.data() + j * j_stride;
    for (int t = 0; t < history_len; ++t) {
      const float* f = frames_flat.data() + t * frame_stride;
      dst[t * 3 + 0] = f[6 + j];
      dst[t * 3 + 1] = f[6 + J + j];
      dst[t * 3 + 2] = f[6 + 2 * J + j];
    }
    const float* s = graph.joint_static_feats.data() + j * 12;
    std::copy(s, s + 12, dst + history_len * 3);

    // Global context = newest frame's [omega_b(3), g_b(3)] + cmd(3)
    std::copy(frames_flat.data(), frames_flat.data() + 6, dst + history_len * 3 + 12);
    std::copy(cmd.begin(), cmd.end(), dst + history_len * 3 + 18);
  }
}

GraphSpec MjcfGraphBuilder::assemble(
    const std::vector<std::string>& joint_names,
    const std::vector<Eigen::Vector3d>& pos_rel,
    const std::vector<Eigen::Vector3d>& axis_b,
    const std::vector<double>& q_nom,
    const std::vector<int>& parent_node,
    const std::vector<int>& tree_depth,
    const std::vector<double>& body_mass,
    const std::vector<double>& torque_limit) {
  const int J = static_cast<int>(joint_names.size());
  const int N = 1 + J;

  GraphSpec spec;
  spec.num_joints = J;
  spec.num_nodes = N;
  spec.joint_names = joint_names;
  spec.q_nom.resize(static_cast<size_t>(J));
  spec.joint_roles.resize(static_cast<size_t>(J));
  spec.joint_static_feats.assign(static_cast<size_t>(J * 12), 0.0f);

  std::vector<Eigen::Vector3d> node_pos(static_cast<size_t>(N), Eigen::Vector3d::Zero());

  for (int a = 0; a < J; ++a) {
    const int role = std::min(tree_depth[a], 2);
    spec.q_nom[a] = static_cast<float>(q_nom[a]);
    spec.joint_roles[a] = role;
    node_pos[1 + a] = pos_rel[a];

    Eigen::Vector3d ax = axis_b[a];
    if (ax.norm() > 1e-8) {
      ax.normalize();
    }

    float* row = spec.joint_static_feats.data() + a * 12;
    row[0] = static_cast<float>(pos_rel[a].x());
    row[1] = static_cast<float>(pos_rel[a].y());
    row[2] = static_cast<float>(pos_rel[a].z());
    row[3] = static_cast<float>(ax.x());
    row[4] = static_cast<float>(ax.y());
    row[5] = static_cast<float>(ax.z());
    row[6] = static_cast<float>(q_nom[a]);
    row[7 + role] = 1.0f;
    row[10] = static_cast<float>(body_mass[a] / 10.0);
    row[11] = (torque_limit[a] > 0.0) ? static_cast<float>(torque_limit[a] / 100.0) : 1.0f;
  }

  spec.adj_mask.assign(static_cast<size_t>(N * N), 0);
  spec.edge_attr.assign(static_cast<size_t>(N * N * 6), 0.0f);

  auto set_edge = [&](int src, int dst, float is_tree, float direction) {
    spec.adj_mask[static_cast<size_t>(src * N + dst)] = 1;
    const Eigen::Vector3d delta = node_pos[dst] - node_pos[src];
    float* e = spec.edge_attr.data() + (src * N + dst) * 6;
    e[0] = static_cast<float>(delta.x());
    e[1] = static_cast<float>(delta.y());
    e[2] = static_cast<float>(delta.z());
    e[3] = static_cast<float>(delta.norm());
    e[4] = is_tree;
    e[5] = direction;
  };

  // 1. Self-loops
  for (int i = 0; i < N; ++i) {
    set_edge(i, i, 0.0f, 0.0f);
  }
  // 2. Global hub edges (base <-> every joint)
  for (int a = 0; a < J; ++a) {
    const int j_node = 1 + a;
    set_edge(0, j_node, 0.0f, 1.0f);
    set_edge(j_node, 0, 0.0f, -1.0f);
  }
  // 3. Kinematic tree edges (overrides hub metadata when parent == 0)
  for (int a = 0; a < J; ++a) {
    const int j_node = 1 + a;
    const int p_node = parent_node[a];
    set_edge(p_node, j_node, 1.0f, 1.0f);
    set_edge(j_node, p_node, 1.0f, -1.0f);
  }

  return spec;
}

GraphSpec MjcfGraphBuilder::make_synthetic_hexapod() {
  const std::array<std::pair<const char*, Eigen::Vector2d>, 6> legs = {{
      {"LF", {0.32, 0.14}},
      {"RF", {0.32, -0.14}},
      {"LM", {0.00, 0.16}},
      {"RM", {0.00, -0.16}},
      {"LH", {-0.32, 0.14}},
      {"RH", {-0.32, -0.14}},
  }};

  std::vector<std::string> names;
  std::vector<Eigen::Vector3d> pos_rel, axis_b;
  std::vector<double> q_nom, mass, torque;
  std::vector<int> parents, depths;

  const std::array<const char*, 3> suffix = {"_HAA", "_HFE", "_KFE"};
  const std::array<Eigen::Vector3d, 3> axes = {{
      {0.0, 0.0, 1.0}, {0.0, 1.0, 0.0}, {0.0, 1.0, 0.0}
  }};
  const std::array<double, 3> q_noms = {0.0, 0.5, -0.8};
  const std::array<double, 3> masses_kg = {2.5, 3.0, 0.8};

  for (int leg_idx = 0; leg_idx < 6; ++leg_idx) {
    const double mx = legs[leg_idx].second.x();
    const double my = legs[leg_idx].second.y();
    const double sign_y = (my >= 0.0) ? 1.0 : -1.0;
    const int base_j = leg_idx * 3;

    const std::array<Eigen::Vector3d, 3> positions = {{
        {mx, my, 0.0},
        {mx, my + 0.08 * sign_y, -0.02},
        {mx, my + 0.12 * sign_y, -0.25},
    }};
    const std::array<int, 3> leg_parents = {0, 1 + base_j, 1 + base_j + 1};

    for (int k = 0; k < 3; ++k) {
      names.push_back(std::string(legs[leg_idx].first) + suffix[k]);
      pos_rel.push_back(positions[k]);
      axis_b.push_back(axes[k]);
      q_nom.push_back(q_noms[k]);
      parents.push_back(leg_parents[k]);
      depths.push_back(k);
      mass.push_back(masses_kg[k]);
      torque.push_back(80.0);
    }
  }

  return assemble(names, pos_rel, axis_b, q_nom, parents, depths, mass, torque);
}

namespace {

std::vector<double> parse_doubles(const char* str) {
  std::vector<double> out;
  if (!str) return out;
  std::istringstream iss(str);
  double val = 0.0;
  while (iss >> val) {
    out.push_back(val);
  }
  return out;
}

Eigen::Vector3d parse_vec3(const char* str, const Eigen::Vector3d& fallback) {
  const auto vals = parse_doubles(str);
  if (vals.size() >= 3) {
    return Eigen::Vector3d(vals[0], vals[1], vals[2]);
  }
  return fallback;
}

Eigen::Quaterniond parse_quat(const char* str) {
  const auto vals = parse_doubles(str);
  if (vals.size() >= 4) {
    return Eigen::Quaterniond(vals[0], vals[1], vals[2], vals[3]).normalized();
  }
  return Eigen::Quaterniond::Identity();
}

double parse_max_abs_range(const char* str) {
  const auto vals = parse_doubles(str);
  if (vals.size() >= 2) {
    return std::max(std::abs(vals[0]), std::abs(vals[1]));
  }
  return 0.0;
}

void collect_defaults(const tinyxml2::XMLElement* def_elem,
                      double inherited_torque,
                      std::unordered_map<std::string, double>& class_torque) {
  double cur_torque = inherited_torque;
  for (const char* tag : {"position", "motor", "general"}) {
    if (const auto* act_def = def_elem->FirstChildElement(tag)) {
      const double t = parse_max_abs_range(act_def->Attribute("forcerange"));
      if (t > 0.0) cur_torque = t;
    }
  }
  if (const char* cls = def_elem->Attribute("class")) {
    class_torque[cls] = cur_torque;
  }
  for (const auto* child = def_elem->FirstChildElement("default"); child;
       child = child->NextSiblingElement("default")) {
    collect_defaults(child, cur_torque, class_torque);
  }
}

void load_xml_chain(const std::filesystem::path& xml_path,
                    std::vector<std::unique_ptr<tinyxml2::XMLDocument>>& docs) {
  auto doc = std::make_unique<tinyxml2::XMLDocument>();
  if (doc->LoadFile(xml_path.c_str()) != tinyxml2::XML_SUCCESS) {
    throw std::runtime_error("Failed to load MJCF XML: " + xml_path.string());
  }
  const auto* root = doc->FirstChildElement("mujoco");
  if (!root) {
    throw std::runtime_error("Missing <mujoco> root in: " + xml_path.string());
  }
  // Load <include> files first, mirroring MuJoCo's in-place XML inclusion
  for (const auto* inc = root->FirstChildElement("include"); inc;
       inc = inc->NextSiblingElement("include")) {
    if (const char* file = inc->Attribute("file")) {
      load_xml_chain(xml_path.parent_path() / file, docs);
    }
  }
  docs.push_back(std::move(doc));
}

// --- Inside the anonymous namespace { ... }, right after load_xml_chain ---

struct ParsedJoint {
  int body_id = -1;
  Eigen::Vector3d xanchor = Eigen::Vector3d::Zero();
  Eigen::Vector3d xaxis = Eigen::Vector3d::UnitZ();
  double q_nom = 0.0;
  double body_mass = 0.0;
};

void walk_body(const tinyxml2::XMLElement* body_elem,
               int parent_body_id,
               const Eigen::Vector3d& p_parent,
               const Eigen::Matrix3d& R_parent,
               const std::vector<double>& qpos_nom,
               size_t& qpos_cursor,
               int& base_body_id,
               std::vector<int>& body_parent,
               std::unordered_map<std::string, ParsedJoint>& joints_by_name) {
  const int body_id = static_cast<int>(body_parent.size());
  body_parent.push_back(parent_body_id);

  const Eigen::Vector3d local_pos =
      parse_vec3(body_elem->Attribute("pos"), Eigen::Vector3d::Zero());
  const Eigen::Quaterniond local_quat = parse_quat(body_elem->Attribute("quat"));

  Eigen::Vector3d p_B = p_parent + R_parent * local_pos;
  Eigen::Matrix3d R_B = R_parent * local_quat.toRotationMatrix();

  // Check if this body owns a <freejoint/> (canonicalize base to origin + identity)
  bool is_free = (body_elem->FirstChildElement("freejoint") != nullptr);
  if (!is_free) {
    for (const auto* j = body_elem->FirstChildElement("joint"); j;
         j = j->NextSiblingElement("joint")) {
      const char* t = j->Attribute("type");
      if (t && std::string(t) == "free") {
        is_free = true;
        break;
      }
    }
  }

  if (is_free) {
    base_body_id = body_id;
    p_B = Eigen::Vector3d::Zero();
    R_B = Eigen::Matrix3d::Identity();
    qpos_cursor += 7;
  }

  double mass = 0.0;
  if (const auto* iner = body_elem->FirstChildElement("inertial")) {
    iner->QueryDoubleAttribute("mass", &mass);
  }

  for (const auto* j = body_elem->FirstChildElement("joint"); j;
       j = j->NextSiblingElement("joint")) {
    const char* t = j->Attribute("type");
    if (t && std::string(t) == "free") continue;

    const double q_j = (qpos_cursor < qpos_nom.size()) ? qpos_nom[qpos_cursor] : 0.0;
    qpos_cursor += 1;

    const Eigen::Vector3d j_pos =
        parse_vec3(j->Attribute("pos"), Eigen::Vector3d::Zero());
    const Eigen::Vector3d j_axis =
        parse_vec3(j->Attribute("axis"), Eigen::Vector3d::UnitZ()).normalized();

    const Eigen::Vector3d xanchor = p_B + R_B * j_pos;
    const Eigen::Vector3d xaxis = (R_B * j_axis).normalized();
    R_B = R_B * Eigen::AngleAxisd(q_j, j_axis).toRotationMatrix();
    p_B = xanchor - R_B * j_pos;

    if (const char* j_name = j->Attribute("name")) {
      joints_by_name[j_name] = ParsedJoint{body_id, xanchor, xaxis, q_j, mass};
    }
  }

  for (const auto* child = body_elem->FirstChildElement("body"); child;
       child = child->NextSiblingElement("body")) {
    walk_body(child, body_id, p_B, R_B, qpos_nom, qpos_cursor, base_body_id,
              body_parent, joints_by_name);
  }
}

} 

GraphSpec MjcfGraphBuilder::from_meta_json(const std::string& meta_json_path) {
  std::ifstream ifs(meta_json_path);
  if (!ifs.is_open()) {
    throw std::runtime_error("Failed to open meta JSON: " + meta_json_path);
  }
  nlohmann::json root;
  ifs >> root;

  const auto& g = root.at("anymal_graph");
  GraphSpec spec;
  spec.num_joints = g.at("num_joints").get<int>();
  spec.num_nodes = g.at("num_nodes").get<int>();
  spec.joint_names = root.at("joint_names").get<std::vector<std::string>>();
  spec.q_nom = root.at("q_nom").get<std::vector<float>>();
  spec.joint_roles = g.at("joint_roles").get<std::vector<int>>();

  spec.joint_static_feats.reserve(static_cast<size_t>(spec.num_joints * 12));
  for (const auto& row : g.at("joint_static_feats")) {
    for (const auto& val : row) {
      spec.joint_static_feats.push_back(val.get<float>());
    }
  }

  spec.adj_mask.reserve(static_cast<size_t>(spec.num_nodes * spec.num_nodes));
  for (const auto& row : g.at("adj_mask")) {
    for (const auto& val : row) {
      spec.adj_mask.push_back(val.get<bool>() ? 1 : 0);
    }
  }

  spec.edge_attr.reserve(static_cast<size_t>(spec.num_nodes * spec.num_nodes * 6));
  for (const auto& row : g.at("edge_attr")) {
    for (const auto& cell : row) {
      for (const auto& val : cell) {
        spec.edge_attr.push_back(val.get<float>());
      }
    }
  }

  return spec;
}

GraphSpec MjcfGraphBuilder::from_mjcf(const std::string& xml_path,
                                      const std::string& keyframe_name) {
  std::vector<std::unique_ptr<tinyxml2::XMLDocument>> docs;
  load_xml_chain(std::filesystem::path(xml_path), docs);

  // 1. Collect <default> torque limits and <keyframe> nominal qpos
  std::unordered_map<std::string, double> class_torque;
  std::vector<double> qpos_nom;
  bool found_named_key = false;

  for (const auto& doc : docs) {
    const auto* root = doc->FirstChildElement("mujoco");
    for (const auto* def = root->FirstChildElement("default"); def;
         def = def->NextSiblingElement("default")) {
      collect_defaults(def, 0.0, class_torque);
    }
    for (const auto* kf = root->FirstChildElement("keyframe"); kf;
         kf = kf->NextSiblingElement("keyframe")) {
      for (const auto* key = kf->FirstChildElement("key"); key;
           key = key->NextSiblingElement("key")) {
        const char* kname = key->Attribute("name");
        const bool match = (kname && keyframe_name == kname);
        if (match || (!found_named_key && qpos_nom.empty())) {
          qpos_nom = parse_doubles(key->Attribute("qpos"));
          if (match) found_named_key = true;
        }
      }
    }
  }

  // 2. Walk every <worldbody> to run forward kinematics
  size_t qpos_cursor = 0;
  int base_body_id = 0;
  std::vector<int> body_parent;
  std::unordered_map<std::string, ParsedJoint> joints_by_name;

  for (const auto& doc : docs) {
    const auto* root = doc->FirstChildElement("mujoco");
    if (const auto* wb = root->FirstChildElement("worldbody")) {
      for (const auto* body = wb->FirstChildElement("body"); body;
           body = body->NextSiblingElement("body")) {
        walk_body(body, -1, Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity(),
                  qpos_nom, qpos_cursor, base_body_id, body_parent, joints_by_name);
      }
    }
  }

  // 3. Collect actuators in declaration order
  std::vector<std::string> joint_names;
  std::vector<double> torque_limits;
  for (const auto& doc : docs) {
    const auto* root = doc->FirstChildElement("mujoco");
    for (const auto* acts = root->FirstChildElement("actuator"); acts;
         acts = acts->NextSiblingElement("actuator")) {
      for (const auto* act = acts->FirstChildElement(); act;
           act = act->NextSiblingElement()) {
        const char* jname = act->Attribute("joint");
        if (!jname) continue;
        joint_names.emplace_back(jname);
        double t_lim = parse_max_abs_range(act->Attribute("forcerange"));
        if (t_lim <= 0.0) {
          if (const char* cls = act->Attribute("class")) {
            auto it = class_torque.find(cls);
            if (it != class_torque.end()) t_lim = it->second;
          }
        }
        torque_limits.push_back(t_lim);
      }
    }
  }

  const int J = static_cast<int>(joint_names.size());
  if (J == 0) {
    throw std::runtime_error("No actuated joints found in MJCF: " + xml_path);
  }

  // 4. Map actuated bodies -> graph nodes, compute parent_node & tree_depth
  std::unordered_map<int, int> body_to_node;
  body_to_node[base_body_id] = 0;

  std::vector<Eigen::Vector3d> pos_rel(J), axis_b(J);
  std::vector<double> q_nom(J), body_mass(J);
  std::vector<int> act_body_id(J);

  for (int a = 0; a < J; ++a) {
    const auto it = joints_by_name.find(joint_names[a]);
    if (it == joints_by_name.end()) {
      throw std::runtime_error("Actuator references unknown joint: " + joint_names[a]);
    }
    const ParsedJoint& pj = it->second;
    act_body_id[a] = pj.body_id;
    body_to_node[pj.body_id] = 1 + a;
    pos_rel[a] = pj.xanchor;
    axis_b[a] = pj.xaxis;
    q_nom[a] = pj.q_nom;
    body_mass[a] = pj.body_mass;
  }

  std::vector<int> parent_node(J, 0);
  for (int a = 0; a < J; ++a) {
    int cur = body_parent[act_body_id[a]];
    while (cur >= 0 && body_to_node.find(cur) == body_to_node.end()) {
      cur = body_parent[cur];
    }
    parent_node[a] = (cur >= 0) ? body_to_node[cur] : 0;
  }

  std::vector<int> tree_depth(J, 0);
  for (int a = 0; a < J; ++a) {
    int depth = 0;
    int p = parent_node[a];
    while (p != 0) {
      depth += 1;
      p = parent_node[p - 1];
    }
    tree_depth[a] = std::min(depth, 2);
  }

  return assemble(joint_names, pos_rel, axis_b, q_nom, parent_node, tree_depth,
                  body_mass, torque_limits);
}


} 