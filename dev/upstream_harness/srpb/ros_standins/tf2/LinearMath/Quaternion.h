// Stand-in for tf2/LinearMath/Quaternion.h (tf2Scalar = double).
//
// Only the members reached by the compiled sources are provided: the 4-scalar
// constructor, setRPY, getX/getY/getZ/getW and x()/y()/z()/w(). setRPY is copied
// verbatim from tf2 (Bullet-derived, zlib licence; reference copy
// /opt/ros/jazzy/include/tf2/tf2/LinearMath/Quaternion.hpp, tf2 0.36.22, identical
// to ROS 1 geometry2 tf2 for this function). tf2Cos/tf2Sin are cos/sin for double.
// Like tf2::QuadWord, the default constructor leaves the storage uninitialised.
#pragma once

#include <cmath>

namespace tf2 {

typedef double tf2Scalar;

inline tf2Scalar tf2Cos(tf2Scalar x) { return cos(x); }
inline tf2Scalar tf2Sin(tf2Scalar x) { return sin(x); }

class Quaternion {
public:
  Quaternion() {}
  Quaternion(const tf2Scalar& x, const tf2Scalar& y, const tf2Scalar& z, const tf2Scalar& w)
  {
    setValue(x, y, z, w);
  }

  void setValue(const tf2Scalar& x, const tf2Scalar& y, const tf2Scalar& z, const tf2Scalar& w)
  {
    m_floats[0] = x;
    m_floats[1] = y;
    m_floats[2] = z;
    m_floats[3] = w;
  }

  void setRPY(const tf2Scalar& roll, const tf2Scalar& pitch, const tf2Scalar& yaw)
  {
    tf2Scalar halfYaw = tf2Scalar(yaw) * tf2Scalar(0.5);
    tf2Scalar halfPitch = tf2Scalar(pitch) * tf2Scalar(0.5);
    tf2Scalar halfRoll = tf2Scalar(roll) * tf2Scalar(0.5);
    tf2Scalar cosYaw = tf2Cos(halfYaw);
    tf2Scalar sinYaw = tf2Sin(halfYaw);
    tf2Scalar cosPitch = tf2Cos(halfPitch);
    tf2Scalar sinPitch = tf2Sin(halfPitch);
    tf2Scalar cosRoll = tf2Cos(halfRoll);
    tf2Scalar sinRoll = tf2Sin(halfRoll);
    setValue(sinRoll * cosPitch * cosYaw - cosRoll * sinPitch * sinYaw, //x
             cosRoll * sinPitch * cosYaw + sinRoll * cosPitch * sinYaw, //y
             cosRoll * cosPitch * sinYaw - sinRoll * sinPitch * cosYaw, //z
             cosRoll * cosPitch * cosYaw + sinRoll * sinPitch * sinYaw); //formerly yzx
  }

  const tf2Scalar& getX() const { return m_floats[0]; }
  const tf2Scalar& getY() const { return m_floats[1]; }
  const tf2Scalar& getZ() const { return m_floats[2]; }
  const tf2Scalar& getW() const { return m_floats[3]; }
  const tf2Scalar& x() const { return m_floats[0]; }
  const tf2Scalar& y() const { return m_floats[1]; }
  const tf2Scalar& z() const { return m_floats[2]; }
  const tf2Scalar& w() const { return m_floats[3]; }

protected:
  tf2Scalar m_floats[4];
};

}  // namespace tf2
