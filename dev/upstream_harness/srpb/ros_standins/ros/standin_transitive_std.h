// Standard-library headers that real ROS 1 message headers make visible
// transitively (generated messages include ros/serialization.h -> ros/time.h
// (<iostream>), ros/message_operations.h (<ostream>), <string>, <vector>,
// <memory>, <map>; the tf2/kdl chain adds more). The pinned SRPB sources use
// std::cout, std::endl, std::array, std::setw and std::setprecision without
// including <iostream>, <array> or <iomanip> themselves, so the stand-in message
// headers provide them. No ROS behaviour is added here.
#pragma once

#include <array>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
