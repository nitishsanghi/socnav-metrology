// Stand-in for ROS 1 people_msgs/Person (string name; geometry_msgs/Point position;
// geometry_msgs/Point velocity; float64 reliability; string[] tagnames; string[] tags).
#pragma once

#include <ros/standin_transitive_std.h>

#include <string>
#include <vector>

#include <geometry_msgs/Point.h>

namespace people_msgs {
struct Person {
  std::string name;
  geometry_msgs::Point position;
  geometry_msgs::Point velocity;
  double reliability = 0.0;
  std::vector<std::string> tagnames;
  std::vector<std::string> tags;
};
}  // namespace people_msgs
