// Stand-in for tf2/impl/utils.h: toQuaternion(geometry_msgs::Quaternion) and getYaw.
// impl::getYaw is copied verbatim from tf2 (reference copy
// /opt/ros/jazzy/include/tf2/tf2/impl/utils.hpp, identical in ROS 1 geometry2).
// toQuaternion follows tf2_geometry_msgs fromMsg: the four components are copied
// into tf2::Quaternion(x, y, z, w) without normalisation.
#pragma once

#include <cmath>

#include <geometry_msgs/Quaternion.h>
#include <tf2/LinearMath/Quaternion.h>

namespace tf2 {
namespace impl {

inline tf2::Quaternion toQuaternion(const geometry_msgs::Quaternion& q)
{
  return tf2::Quaternion(q.x, q.y, q.z, q.w);
}

inline double getYaw(const tf2::Quaternion& q)
{
  double yaw;

  double sqw;
  double sqx;
  double sqy;
  double sqz;

  sqx = q.x() * q.x();
  sqy = q.y() * q.y();
  sqz = q.z() * q.z();
  sqw = q.w() * q.w();

  // Cases derived from https://orbitalstation.wordpress.com/tag/quaternion/
  // normalization added from urdfom_headers
  double sarg = -2 * (q.x() * q.z() - q.w() * q.y()) / (sqx + sqy + sqz + sqw);

  if (sarg <= -0.99999) {
    yaw = -2 * atan2(q.y(), q.x());
  } else if (sarg >= 0.99999) {
    yaw = 2 * atan2(q.y(), q.x());
  } else {
    yaw = atan2(2 * (q.x() * q.y() + q.w() * q.z()), sqw + sqx - sqy - sqz);
  }
  return yaw;
}

}  // namespace impl
}  // namespace tf2
