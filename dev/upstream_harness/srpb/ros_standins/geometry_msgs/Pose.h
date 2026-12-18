// Stand-in for ROS 1 geometry_msgs/Pose.
#pragma once

#include <ros/standin_transitive_std.h>

#include <geometry_msgs/Point.h>
#include <geometry_msgs/Quaternion.h>

namespace geometry_msgs {
struct Pose {
  Point position;
  Quaternion orientation;
};
}  // namespace geometry_msgs
