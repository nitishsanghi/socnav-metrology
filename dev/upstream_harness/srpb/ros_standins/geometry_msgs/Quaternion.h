// Stand-in for ROS 1 geometry_msgs/Quaternion. NOTE: ROS 1 generated messages
// zero-initialise every field, including w (ROS 2 defaults w to 1.0).
#pragma once

#include <ros/standin_transitive_std.h>

namespace geometry_msgs {
struct Quaternion {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  double w = 0.0;
};
}  // namespace geometry_msgs
