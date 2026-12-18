// Stand-in for ROS 1 geometry_msgs/Point (float64 x, y, z; zero-initialised as by
// the genmsg-generated default constructor).
#pragma once

#include <ros/standin_transitive_std.h>

namespace geometry_msgs {
struct Point {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};
}  // namespace geometry_msgs
