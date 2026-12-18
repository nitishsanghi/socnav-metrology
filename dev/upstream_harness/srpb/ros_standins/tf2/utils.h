// Stand-in for tf2/utils.h (getYaw only). As in ROS 1, where tf2/utils.h pulls in
// tf2_geometry_msgs and therefore every geometry_msgs type, the message stand-ins
// are included transitively (robot_data.h relies on this for PoseStamped).
#pragma once

#include <tf2/impl/utils.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>

namespace tf2 {

template <class A>
double getYaw(const A& a)
{
  tf2::Quaternion q = impl::toQuaternion(a);
  return impl::getYaw(q);
}

}  // namespace tf2
