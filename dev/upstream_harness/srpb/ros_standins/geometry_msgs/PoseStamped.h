// Stand-in for ROS 1 geometry_msgs/PoseStamped.
#pragma once

#include <ros/standin_transitive_std.h>

#include <std_msgs/Header.h>
#include <geometry_msgs/Pose.h>

namespace geometry_msgs {
struct PoseStamped {
  std_msgs::Header header;
  Pose pose;
};
}  // namespace geometry_msgs
