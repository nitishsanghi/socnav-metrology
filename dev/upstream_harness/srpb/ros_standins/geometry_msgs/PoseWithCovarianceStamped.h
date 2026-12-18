// Stand-in for ROS 1 geometry_msgs/PoseWithCovarianceStamped.
#pragma once

#include <ros/standin_transitive_std.h>

#include <std_msgs/Header.h>
#include <geometry_msgs/PoseWithCovariance.h>

namespace geometry_msgs {
struct PoseWithCovarianceStamped {
  std_msgs::Header header;
  PoseWithCovariance pose;
};
}  // namespace geometry_msgs
