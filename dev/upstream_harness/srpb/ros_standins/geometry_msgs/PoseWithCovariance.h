// Stand-in for ROS 1 geometry_msgs/PoseWithCovariance. ROS 1 generates fixed-size
// float64[36] arrays as boost::array<double, 36>, zero-filled by the default
// constructor (covariance.assign(0.0)); the same boost type is used here.
#pragma once

#include <ros/standin_transitive_std.h>

#include <boost/array.hpp>

#include <geometry_msgs/Pose.h>

namespace geometry_msgs {
struct PoseWithCovariance {
  PoseWithCovariance() { covariance.assign(0.0); }
  Pose pose;
  boost::array<double, 36> covariance;
};
}  // namespace geometry_msgs
