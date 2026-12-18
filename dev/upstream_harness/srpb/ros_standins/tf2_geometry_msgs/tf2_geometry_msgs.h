// Stand-in for tf2_geometry_msgs/tf2_geometry_msgs.h.
//
// Frame transforms are used only by people_msgs_utils Person::transform and
// Group::transform, which srpb_evaluation never calls (they belong to the ROS
// logger callbacks). They are declared so the unmodified person.cpp / group.cpp
// compile, and every body throws, so an accidental call cannot silently return a
// fabricated value.
#pragma once

#include <stdexcept>
#include <string>

#include <boost/array.hpp>

#include <geometry_msgs/Point.h>
#include <geometry_msgs/PointStamped.h>
#include <geometry_msgs/Pose.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/PoseWithCovariance.h>
#include <geometry_msgs/PoseWithCovarianceStamped.h>
#include <geometry_msgs/Quaternion.h>
#include <geometry_msgs/Transform.h>
#include <geometry_msgs/TransformStamped.h>
#include <geometry_msgs/Vector3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Transform.h>

namespace tf2 {

[[noreturn]] inline void standinTransformNotAvailable(const char* what)
{
  throw std::logic_error(std::string("SRPB harness stand-in: ") + what +
                         " is not used by srpb_evaluation and is not provided");
}

inline void doTransform(const geometry_msgs::PoseWithCovarianceStamped&, geometry_msgs::PoseWithCovarianceStamped&,
                        const geometry_msgs::TransformStamped&)
{
  standinTransformNotAvailable("tf2::doTransform(PoseWithCovarianceStamped)");
}

inline void doTransform(const geometry_msgs::PointStamped&, geometry_msgs::PointStamped&,
                        const geometry_msgs::TransformStamped&)
{
  standinTransformNotAvailable("tf2::doTransform(PointStamped)");
}

inline void fromMsg(const geometry_msgs::Transform&, tf2::Transform&)
{
  standinTransformNotAvailable("tf2::fromMsg(Transform)");
}

inline boost::array<double, 36> transformCovariance(const boost::array<double, 36>&, const tf2::Transform&)
{
  standinTransformNotAvailable("tf2::transformCovariance");
}

}  // namespace tf2
