"""Launch the complete Phase 3 C++ ROS 2 stack (Days 9-14) for live stair teleop."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory("rl_policy_cpp")
    rviz_cfg = os.path.join(pkg_share, "config", "teleop_stairs.rviz")

    start_x_arg = DeclareLaunchArgument("start_x", default_value="-8.0")
    start_y_arg = DeclareLaunchArgument("start_y", default_value="0.0")
    start_yaw_arg = DeclareLaunchArgument("start_yaw", default_value="0.0")
    use_rviz_arg = DeclareLaunchArgument("use_rviz", default_value="true")
    use_viewer_arg = DeclareLaunchArgument("use_viewer", default_value="true")
    enable_viewer_teleop_arg = DeclareLaunchArgument("enable_viewer_teleop", default_value="true")
    enable_camera_arg = DeclareLaunchArgument("enable_camera", default_value="true")
    camera_rate_hz_arg = DeclareLaunchArgument("camera_rate_hz", default_value="50.0")
    use_yolo_arg = DeclareLaunchArgument("use_yolo", default_value="true")
    use_fusion_arg = DeclareLaunchArgument("use_fusion", default_value="true")
    use_hlc_arg = DeclareLaunchArgument("use_hlc", default_value="false")
    hlc_mode_arg = DeclareLaunchArgument("hlc_mode", default_value="STOP")
    use_llm_arg = DeclareLaunchArgument("use_llm", default_value="false")
    llm_model_arg = DeclareLaunchArgument("llm_model", default_value="qwen2.5:3b")
    map_path_arg = DeclareLaunchArgument(
        "map_path",
        default_value=(
            "/wpf/Programming/Python/Deep_Learning/Relational_Bias_for_Morphological_Generalization/"
            "morpho_v2/maps/apartment_map.json"
        ),
    )

    mujoco_node = Node(
        package="mujoco_sim_cpp",
        executable="mujoco_sim_node",
        name="mujoco_sim_node",
        output="screen",
        parameters=[
            {
                "start_x": ParameterValue(LaunchConfiguration("start_x"), value_type=float),
                "start_y": ParameterValue(LaunchConfiguration("start_y"), value_type=float),
                "start_yaw": ParameterValue(LaunchConfiguration("start_yaw"), value_type=float),
                "use_viewer": ParameterValue(LaunchConfiguration("use_viewer"), value_type=bool),
                "enable_viewer_teleop": ParameterValue(
                    LaunchConfiguration("enable_viewer_teleop"), value_type=bool
                ),
                "enable_camera": ParameterValue(
                    LaunchConfiguration("enable_camera"), value_type=bool
                ),
                "camera_rate_hz": ParameterValue(
                    LaunchConfiguration("camera_rate_hz"), value_type=float
                ),
            }
        ],
    )

    elevation_node = Node(
        package="elevation_map_cpp",
        executable="elevation_map_node",
        name="elevation_map_node",
        output="screen",
    )

    policy_node = Node(
        package="rl_policy_cpp",
        executable="rl_policy_node",
        name="rl_policy_node",
        output="screen",
    )

    yolo_node = Node(
        package="vision_yolo_cpp",
        executable="vision_yolo_node",
        name="vision_yolo_node",
        condition=IfCondition(LaunchConfiguration("use_yolo")),
        output="screen",
    )

    fusion_node = Node(
        package="lidar_cam_fusion_cpp",
        executable="lidar_cam_fusion_node",
        name="lidar_cam_fusion_node",
        condition=IfCondition(LaunchConfiguration("use_fusion")),
        output="screen",
    )

    hlc_node = Node(
        package="hlc_policy_cpp",
        executable="hlc_policy_node",
        name="hlc_policy_node",
        condition=IfCondition(LaunchConfiguration("use_hlc")),
        parameters=[
            {
                "default_mode": LaunchConfiguration("hlc_mode"),
            }
        ],
        output="screen",
    )

    llm_node = Node(
        package="llm_planner_py",
        executable="llm_planner_node",
        name="llm_planner_node",
        condition=IfCondition(LaunchConfiguration("use_llm")),
        parameters=[
            {
                "model": LaunchConfiguration("llm_model"),
                "map_path": LaunchConfiguration("map_path"),
            }
        ],
        output="screen",
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", rviz_cfg],
        condition=IfCondition(LaunchConfiguration("use_rviz")),
        output="screen",
    )

    return LaunchDescription(
        [
            start_x_arg,
            start_y_arg,
            start_yaw_arg,
            use_rviz_arg,
            use_viewer_arg,
            enable_viewer_teleop_arg,
            enable_camera_arg,
            camera_rate_hz_arg,
            use_yolo_arg,
            use_fusion_arg,
            use_hlc_arg,
            hlc_mode_arg,
            use_llm_arg,
            llm_model_arg,
            map_path_arg,
            mujoco_node,
            elevation_node,
            policy_node,
            yolo_node,
            fusion_node,
            hlc_node,
            llm_node,
            rviz_node,
        ]
    )
