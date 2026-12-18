// Stand-in for ROS 1 std_msgs/Header (genmsg C++ layout; fields zero-initialised
// as by the generated default constructor). Only frame_id is read by the compiled
// sources (inside never-called transform() methods).
#pragma once

#include <ros/standin_transitive_std.h>

#include <cstdint>
#include <string>

namespace ros {
struct Time {
  uint32_t sec = 0;
  uint32_t nsec = 0;
};
}  // namespace ros

namespace std_msgs {
struct Header {
  uint32_t seq = 0;
  ros::Time stamp;
  std::string frame_id;
};
}  // namespace std_msgs
