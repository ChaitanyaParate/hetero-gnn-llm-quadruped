#include "lidar_cam_fusion_cpp/lidar_cam_fusion_node.hpp"

#include <cstdio>
#include <cstring>
#include <iomanip>
#include <sstream>

#include "sensor_msgs/msg/point_field.hpp"
#include "tf2/exceptions.h"
#include "tf2/time.h"

namespace lidar_cam_fusion {

namespace {

Eigen::Isometry3d tf_to_isometry(const geometry_msgs::msg::TransformStamped& tf) {
  const auto& t = tf.transform.translation;
  const auto& q = tf.transform.rotation;
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.linear() = Eigen::Quaterniond(q.w, q.x, q.y, q.z).normalized().toRotationMatrix();
  T.translation() = Eigen::Vector3d(t.x, t.y, t.z);
  return T;
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (const char ch : s) {
    if (ch == '"' || ch == '\\') {
      out.push_back('\\');
      out.push_back(ch);
    } else if (ch == '\n' || ch == '\r' || ch == '\t') {
      out.push_back(' ');
    } else {
      out.push_back(ch);
    }
  }
  return out;
}

void assign_marker_color(const std::string& label,
                         float& r,
                         float& g,
                         float& b) {
  if (label.find("green") != std::string::npos || label.find("plant") != std::string::npos) {
    r = 0.20f; g = 0.85f; b = 0.35f;
  } else if (label.find("orange") != std::string::npos || label.find("cone") != std::string::npos) {
    r = 1.00f; g = 0.55f; b = 0.12f;
  } else if (label.find("blue") != std::string::npos || label.find("backpack") != std::string::npos) {
    r = 0.25f; g = 0.55f; b = 1.00f;
  } else if (label.find("red") != std::string::npos) {
    r = 0.95f; g = 0.25f; b = 0.25f;
  } else if (label.find("yellow") != std::string::npos) {
    r = 0.95f; g = 0.85f; b = 0.20f;
  } else if (label.find("brown") != std::string::npos || label.find("wood") != std::string::npos) {
    r = 0.72f; g = 0.50f; b = 0.28f;
  } else {
    r = 0.20f; g = 0.90f; b = 0.95f;
  }
}

}  // namespace

LidarCamFusionNode::LidarCamFusionNode() : Node("lidar_cam_fusion_node") {
  const std::string lidar_topic =
      this->declare_parameter<std::string>("lidar_topic", "/lidar/points");
  const std::string camera_info_topic =
      this->declare_parameter<std::string>("camera_info_topic", "/camera/camera_info");
  const std::string detections_topic =
      this->declare_parameter<std::string>("detections_topic", "/detections_2d");

  world_frame_ = this->declare_parameter<std::string>("world_frame", "odom");
  base_frame_ = this->declare_parameter<std::string>("base_frame", "base");
  camera_frame_ = this->declare_parameter<std::string>("camera_frame", "head_cam_optical");
  lidar_frame_ = this->declare_parameter<std::string>("lidar_frame", "lidar_link");

  FusionConfig cfg;
  cfg.min_depth_m = this->declare_parameter<double>("min_depth_m", 0.25);
  cfg.max_depth_m = this->declare_parameter<double>("max_depth_m", 12.0);
  cfg.depth_band_m = this->declare_parameter<double>("depth_band_m", 0.35);
  cfg.min_points = this->declare_parameter<int>("min_points", 1);
  fuser_ = LidarCamFuser(cfg);

  tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

  lidar_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
      lidar_topic,
      rclcpp::SensorDataQoS().keep_last(1),
      std::bind(&LidarCamFusionNode::on_lidar, this, std::placeholders::_1));

  cam_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
      camera_info_topic,
      10,
      std::bind(&LidarCamFusionNode::on_camera_info, this, std::placeholders::_1));

  det2d_sub_ = this->create_subscription<vision_msgs::msg::Detection2DArray>(
      detections_topic,
      10,
      std::bind(&LidarCamFusionNode::on_detections, this, std::placeholders::_1));

  det3d_pub_ = this->create_publisher<vision_msgs::msg::Detection3DArray>("/detections_3d", 10);
  scene_json_pub_ = this->create_publisher<std_msgs::msg::String>("/scene_objects", 10);
  marker_pub_ =
      this->create_publisher<visualization_msgs::msg::MarkerArray>("/scene_objects/markers", 10);

  RCLCPP_INFO(
      this->get_logger(),
      "Started lidar_cam_fusion_node | lidar=%s | info=%s | det2d=%s | world=%s",
      lidar_topic.c_str(),
      camera_info_topic.c_str(),
      detections_topic.c_str(),
      world_frame_.c_str());
}

void LidarCamFusionNode::on_camera_info(const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
  cam_.fx = msg->k[0];
  cam_.fy = msg->k[4];
  cam_.cx = msg->k[2];
  cam_.cy = msg->k[5];
  cam_.width = static_cast<int>(msg->width);
  cam_.height = static_cast<int>(msg->height);
}

void LidarCamFusionNode::on_lidar(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
  int off_x = -1;
  int off_y = -1;
  int off_z = -1;
  for (const auto& f : msg->fields) {
    if (f.datatype != sensor_msgs::msg::PointField::FLOAT32) {
      continue;
    }
    if (f.name == "x") off_x = static_cast<int>(f.offset);
    if (f.name == "y") off_y = static_cast<int>(f.offset);
    if (f.name == "z") off_z = static_cast<int>(f.offset);
  }
  if (off_x < 0 || off_y < 0 || off_z < 0 || msg->point_step < 12) {
    return;
  }

  const size_t npts = static_cast<size_t>(msg->width) * static_cast<size_t>(msg->height);
  latest_lidar_pts_.clear();
  latest_lidar_pts_.reserve(npts);
  latest_lidar_frame_ = msg->header.frame_id.empty() ? lidar_frame_ : msg->header.frame_id;

  const uint8_t* raw = msg->data.data();
  const size_t step = static_cast<size_t>(msg->point_step);
  const size_t total = msg->data.size();

  for (size_t i = 0; i < npts; ++i) {
    const size_t base = i * step;
    if (base + step > total) {
      break;
    }
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    std::memcpy(&x, raw + base + static_cast<size_t>(off_x), sizeof(float));
    std::memcpy(&y, raw + base + static_cast<size_t>(off_y), sizeof(float));
    std::memcpy(&z, raw + base + static_cast<size_t>(off_z), sizeof(float));
    if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
      latest_lidar_pts_.emplace_back(x, y, z);
    }
  }
}

bool LidarCamFusionNode::lookup_isometry(const std::string& target_frame,
                                         const std::string& source_frame,
                                         const rclcpp::Time& stamp,
                                         Eigen::Isometry3d& out_T) const {
  if (stamp.nanoseconds() == 0) {
    try {
      const auto tf = tf_buffer_->lookupTransform(target_frame, source_frame, tf2::TimePointZero);
      out_T = tf_to_isometry(tf);
      return true;
    } catch (const tf2::TransformException&) {
      return false;
    }
  }
  try {
    const auto tf = tf_buffer_->lookupTransform(
        target_frame, source_frame, stamp, tf2::durationFromSec(0.02));
    out_T = tf_to_isometry(tf);
    return true;
  } catch (const tf2::TransformException&) {
    try {
      const auto tf = tf_buffer_->lookupTransform(target_frame, source_frame, tf2::TimePointZero);
      out_T = tf_to_isometry(tf);
      return true;
    } catch (const tf2::TransformException&) {
      return false;
    }
  }
}

void LidarCamFusionNode::on_detections(const vision_msgs::msg::Detection2DArray::SharedPtr msg) {
  if (!cam_.valid() || latest_lidar_pts_.empty()) {
    return;
  }

  const std::string cam_frame =
      msg->header.frame_id.empty() ? camera_frame_ : msg->header.frame_id;
  const rclcpp::Time stamp(msg->header.stamp);

  Eigen::Isometry3d T_cam_from_lidar = Eigen::Isometry3d::Identity();
  Eigen::Isometry3d T_base_from_cam = Eigen::Isometry3d::Identity();
  Eigen::Isometry3d T_odom_from_cam = Eigen::Isometry3d::Identity();

  const rclcpp::Time zero_time(0, 0, this->get_clock()->get_clock_type());
  if (!lookup_isometry(cam_frame, latest_lidar_frame_, zero_time, T_cam_from_lidar) ||
      !lookup_isometry(base_frame_, cam_frame, zero_time, T_base_from_cam) ||
      !lookup_isometry(world_frame_, cam_frame, stamp, T_odom_from_cam)) {
    RCLCPP_WARN_THROTTLE(
        this->get_logger(),
        *this->get_clock(),
        3000,
        "Waiting for TF (%s <- %s, %s <- %s, %s <- %s)",
        cam_frame.c_str(),
        latest_lidar_frame_.c_str(),
        base_frame_.c_str(),
        cam_frame.c_str(),
        world_frame_.c_str(),
        cam_frame.c_str());
    return;
  }

  std::vector<Box2D> boxes;
  boxes.reserve(msg->detections.size());
  for (const auto& d : msg->detections) {
    Box2D b;
    if (!d.results.empty() && !d.results[0].hypothesis.class_id.empty()) {
      b.label = d.results[0].hypothesis.class_id;
      b.score = static_cast<float>(d.results[0].hypothesis.score);
    } else {
      b.label = d.id;
      b.score = 0.0f;
    }
    const float cx = static_cast<float>(d.bbox.center.position.x);
    const float cy = static_cast<float>(d.bbox.center.position.y);
    const float hw = 0.5f * static_cast<float>(d.bbox.size_x);
    const float hh = 0.5f * static_cast<float>(d.bbox.size_y);
    b.x1 = cx - hw;
    b.y1 = cy - hh;
    b.x2 = cx + hw;
    b.y2 = cy + hh;
    boxes.push_back(std::move(b));
  }

  const auto fused = fuser_.fuse(
      latest_lidar_pts_, boxes, cam_, T_cam_from_lidar, T_base_from_cam, T_odom_from_cam);

  // 1. /detections_3d (world/odom frame)
  vision_msgs::msg::Detection3DArray out3d;
  out3d.header.stamp = msg->header.stamp;
  out3d.header.frame_id = world_frame_;
  out3d.detections.reserve(fused.size());

  // 2. /scene_objects compact JSON for Day 19 LLM planner
  std::ostringstream json;
  json << std::fixed << std::setprecision(2);
  json << "{\"frame\":\"" << json_escape(world_frame_) << "\",\"objects\":[";

  // 3. /scene_objects/markers (DELETEALL + CUBE + TEXT_VIEW_FACING per object)
  visualization_msgs::msg::MarkerArray markers;
  markers.markers.reserve(1 + 2 * fused.size());
  {
    visualization_msgs::msg::Marker clear;
    clear.header.stamp = msg->header.stamp;
    clear.header.frame_id = world_frame_;
    clear.ns = "scene_objects";
    clear.id = 0;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    markers.markers.push_back(clear);
  }

  for (size_t i = 0; i < fused.size(); ++i) {
    const auto& obj = fused[i];

    // Detection3D
    vision_msgs::msg::Detection3D d3;
    d3.header = out3d.header;
    d3.id = obj.label;
    d3.bbox.center.position.x = obj.pos_odom.x();
    d3.bbox.center.position.y = obj.pos_odom.y();
    d3.bbox.center.position.z = obj.pos_odom.z();
    d3.bbox.center.orientation.x = 0.0;
    d3.bbox.center.orientation.y = 0.0;
    d3.bbox.center.orientation.z = 0.0;
    d3.bbox.center.orientation.w = 1.0;
    d3.bbox.size.x = obj.size_odom.x();
    d3.bbox.size.y = obj.size_odom.y();
    d3.bbox.size.z = obj.size_odom.z();
    vision_msgs::msg::ObjectHypothesisWithPose hyp;
    hyp.hypothesis.class_id = obj.label;
    hyp.hypothesis.score = static_cast<double>(obj.score);
    d3.results.push_back(hyp);
    out3d.detections.push_back(std::move(d3));

    // JSON entry
    if (i > 0) json << ",";
    json << "{\"label\":\"" << json_escape(obj.label)
         << "\",\"score\":" << obj.score
         << ",\"dist_m\":" << obj.distance_m
         << ",\"bearing_deg\":" << obj.bearing_deg
         << ",\"pos_odom\":[" << obj.pos_odom.x() << "," << obj.pos_odom.y() << "," << obj.pos_odom.z() << "]"
         << ",\"pos_base\":[" << obj.pos_base.x() << "," << obj.pos_base.y() << "," << obj.pos_base.z() << "]"
         << ",\"size\":[" << obj.size_odom.x() << "," << obj.size_odom.y() << "," << obj.size_odom.z() << "]"
         << ",\"n_pts\":" << obj.num_points << "}";

    // RViz2 CUBE + floating TEXT label
    float r = 0.2f;
    float g = 0.9f;
    float b = 0.95f;
    assign_marker_color(obj.label, r, g, b);

    visualization_msgs::msg::Marker box_m;
    box_m.header = out3d.header;
    box_m.ns = "scene_objects";
    box_m.id = static_cast<int>(1 + 2 * i);
    box_m.type = visualization_msgs::msg::Marker::CUBE;
    box_m.action = visualization_msgs::msg::Marker::ADD;
    box_m.pose.position.x = obj.pos_odom.x();
    box_m.pose.position.y = obj.pos_odom.y();
    box_m.pose.position.z = obj.pos_odom.z();
    box_m.pose.orientation.w = 1.0;
    box_m.scale.x = obj.size_odom.x();
    box_m.scale.y = obj.size_odom.y();
    box_m.scale.z = obj.size_odom.z();
    box_m.color.r = r;
    box_m.color.g = g;
    box_m.color.b = b;
    box_m.color.a = 0.45f;
    markers.markers.push_back(box_m);

    char txt_buf[128];
    std::snprintf(txt_buf, sizeof(txt_buf), "%s %.1fm", obj.label.c_str(), obj.distance_m);

    visualization_msgs::msg::Marker txt_m;
    txt_m.header = out3d.header;
    txt_m.ns = "scene_objects";
    txt_m.id = static_cast<int>(2 + 2 * i);
    txt_m.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
    txt_m.action = visualization_msgs::msg::Marker::ADD;
    txt_m.pose.position.x = obj.pos_odom.x();
    txt_m.pose.position.y = obj.pos_odom.y();
    txt_m.pose.position.z = obj.pos_odom.z() + 0.5 * obj.size_odom.z() + 0.20;
    txt_m.pose.orientation.w = 1.0;
    txt_m.scale.z = 0.22;
    txt_m.color.r = 1.0f;
    txt_m.color.g = 1.0f;
    txt_m.color.b = 1.0f;
    txt_m.color.a = 0.95f;
    txt_m.text = txt_buf;
    markers.markers.push_back(txt_m);
  }
  json << "]}";

  det3d_pub_->publish(out3d);
  std_msgs::msg::String json_msg;
  json_msg.data = json.str();
  scene_json_pub_->publish(json_msg);
  marker_pub_->publish(markers);

  if (!fused.empty()) {
    RCLCPP_INFO_THROTTLE(
        this->get_logger(),
        *this->get_clock(),
        2000,
        "Fusion 3D | %zu objs | nearest='%s' dist=%.2fm bearing=%+.1f deg (%d pts)",
        fused.size(),
        fused[0].label.c_str(),
        fused[0].distance_m,
        fused[0].bearing_deg,
        fused[0].num_points);
  } else {
    RCLCPP_INFO_THROTTLE(
        this->get_logger(),
        *this->get_clock(),
        2000,
        "Fusion 3D | 0 objs (det2d=%zu, lidar_pts=%zu)",
        boxes.size(),
        latest_lidar_pts_.size());
  }
}

}  // namespace lidar_cam_fusion
