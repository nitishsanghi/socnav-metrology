// Stand-in for ROS 1 people_msgs/People (Header header; Person[] people).
#pragma once

#include <ros/standin_transitive_std.h>

#include <vector>

#include <std_msgs/Header.h>
#include <people_msgs/Person.h>

namespace people_msgs {
struct People {
  std_msgs::Header header;
  std::vector<Person> people;
};
}  // namespace people_msgs
