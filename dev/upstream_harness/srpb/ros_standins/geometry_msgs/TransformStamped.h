// Stand-in for ROS 1 geometry_msgs/TransformStamped.
#pragma once

#include <ros/standin_transitive_std.h>

#include <string>

#include <std_msgs/Header.h>
#include <geometry_msgs/Transform.h>

namespace geometry_msgs {
struct TransformStamped {
  std_msgs::Header header;
  std::string child_frame_id;
  Transform transform;
};
}  // namespace geometry_msgs
