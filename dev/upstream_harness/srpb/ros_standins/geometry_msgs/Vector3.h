// Stand-in for ROS 1 geometry_msgs/Vector3 (float64 x, y, z).
#pragma once

#include <ros/standin_transitive_std.h>

namespace geometry_msgs {
struct Vector3 {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};
}  // namespace geometry_msgs
