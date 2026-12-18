// Stand-in for ROS 1 geometry_msgs/PointStamped.
#pragma once

#include <ros/standin_transitive_std.h>

#include <std_msgs/Header.h>
#include <geometry_msgs/Point.h>

namespace geometry_msgs {
struct PointStamped {
  std_msgs::Header header;
  Point point;
};
}  // namespace geometry_msgs
