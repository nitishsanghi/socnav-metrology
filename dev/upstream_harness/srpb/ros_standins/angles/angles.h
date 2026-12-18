// Stand-in for the ROS `angles` package header <angles/angles.h> (BSD-3, Willow Garage).
//
// Only the functions reached by the compiled SRPB / social_nav_utils sources are
// provided. Bodies are copied verbatim from the ROS angles package
// (reference copy: /opt/ros/jazzy/include/angles/angles/angles.h, angles 1.16.1;
// SHA-256 recorded in NOTES.md). The ROS 1 Melodic/Noetic releases targeted by
// SRPB ship the same from_degrees/shortest_angular_distance bodies; older angles
// releases implemented normalize_angle_positive with a double fmod. That legacy
// variant is selectable with -DSRPB_STANDIN_ANGLES_LEGACY so the harness can show
// the fixtures do not depend on the choice (see NOTES.md).
#pragma once

#include <cmath>

namespace angles {

static inline double from_degrees(double degrees)
{
  return degrees * M_PI / 180.0;
}

static inline double to_degrees(double radians)
{
  return radians * 180.0 / M_PI;
}

#ifndef SRPB_STANDIN_ANGLES_LEGACY
static inline double normalize_angle_positive(double angle)
{
  const double result = fmod(angle, 2.0*M_PI);
  if(result < 0) return result + 2.0*M_PI;
  return result;
}

static inline double normalize_angle(double angle)
{
  const double result = fmod(angle + M_PI, 2.0*M_PI);
  if(result <= 0.0) return result + M_PI;
  return result - M_PI;
}
#else
// Legacy ROS angles (<= 1.9.11) formulation.
static inline double normalize_angle_positive(double angle)
{
  return fmod(fmod(angle, 2.0*M_PI) + 2.0*M_PI, 2.0*M_PI);
}

static inline double normalize_angle(double angle)
{
  double a = normalize_angle_positive(angle);
  if (a > M_PI)
    a -= 2.0 *M_PI;
  return a;
}
#endif

static inline double shortest_angular_distance(double from, double to)
{
  return normalize_angle(to-from);
}

}  // namespace angles
