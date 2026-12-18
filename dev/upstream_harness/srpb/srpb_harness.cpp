// Dev-only driver that executes pinned, unmodified SRPB metric code.
//
// This file is project code (not upstream). It builds the upstream input objects
// (srpb::logger::RobotData, people_msgs_utils::Person) exactly the way the
// upstream log parsers RobotLogger::robotFromString and
// PeopleLogger::personFromString build them from a log line (orientation and
// angular velocity through tf2::Quaternion::setRPY(0, 0, value); covariance
// entries at the upstream indices), then constructs the upstream metric classes
// with the default parameters of srpb_evaluation/src/main.cpp and prints the
// public getters. Numbers are read with strtod (hex-float or decimal, exact) and
// written with %.17g (exact round trip).
//
// Usage: srpb_harness <case_file> <mode>
//   modes: psi | psi_component | vsm | hsm | chc | plen | mef | goal | robot_all
// Result lines start with "@@ "; any other stdout line is upstream output.

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

#include <srpb_logger/robot_data.h>
#include <people_msgs_utils/person.h>
#include <social_nav_utils/personal_space_intrusion.h>

#include <srpb_evaluation/metrics/cumulative_heading_change.h>
#include <srpb_evaluation/metrics/goal_reached.h>
#include <srpb_evaluation/metrics/heading_change_smoothness.h>
#include <srpb_evaluation/metrics/motion_efficiency.h>
#include <srpb_evaluation/metrics/path_linear_length.h>
#include <srpb_evaluation/metrics/personal_space_instrusion.h>
#include <srpb_evaluation/metrics/velocity_smoothness.h>

using srpb::logger::RobotData;
using people_msgs_utils::Person;

namespace {

// RobotLogger::COVARIANCE_UNKNOWN (robot_logger.h); robot_logger.h itself is not
// compiled because it pulls in the ROS node machinery.
constexpr double ROBOT_COVARIANCE_UNKNOWN = 1000000.0;

// Default parameters of srpb_evaluation/src/main.cpp (pinned commit).
struct Params {
  double personal_space_threshold = 0.50;
  double goal_tolerance_xy = 0.2;
  double goal_tolerance_yaw = 0.2;
};

struct Component {
  double px, py, pyaw, cxx, cxy, cyx, cyy, var_front, var_rear, var_side, rx, ry;
  bool unify;
};

class Tokens {
public:
  explicit Tokens(std::istream& in) {
    std::string token;
    while (in >> token) tokens_.push_back(token);
  }
  bool done() const { return pos_ >= tokens_.size(); }
  std::string word() {
    if (done()) throw std::runtime_error("harness: unexpected end of case file");
    return tokens_[pos_++];
  }
  double real() {
    const std::string text = word();
    errno = 0;
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0') throw std::runtime_error("harness: bad number " + text);
    return value;
  }
  unsigned long integer() { return std::stoul(word()); }

private:
  std::vector<std::string> tokens_;
  size_t pos_ = 0;
};

geometry_msgs::Quaternion quaternionFromYaw(double yaw) {
  // As in robotFromString / personFromString: quat.setRPY(0.0, 0.0, value).
  tf2::Quaternion quat;
  quat.setRPY(0.0, 0.0, yaw);
  geometry_msgs::Quaternion q;
  q.x = quat.getX();
  q.y = quat.getY();
  q.z = quat.getZ();
  q.w = quat.getW();
  return q;
}

// Field order follows RobotLogger::robotToString (23 values after the timestamp).
RobotData readRobot(Tokens& t) {
  geometry_msgs::PoseWithCovariance pose;
  pose.pose.position.x = t.real();
  pose.pose.position.y = t.real();
  pose.pose.position.z = t.real();
  pose.pose.orientation = quaternionFromYaw(t.real());
  pose.covariance.at(RobotData::COV_XX_INDEX) = t.real();
  pose.covariance.at(RobotData::COV_XY_INDEX) = t.real();
  pose.covariance.at(RobotData::COV_YX_INDEX) = t.real();
  pose.covariance.at(RobotData::COV_YY_INDEX) = t.real();
  pose.covariance.at(RobotData::COV_ZZ_INDEX) = ROBOT_COVARIANCE_UNKNOWN;
  pose.covariance.at(RobotData::COV_ROLLROLL_INDEX) = ROBOT_COVARIANCE_UNKNOWN;
  pose.covariance.at(RobotData::COV_PITCHPITCH_INDEX) = ROBOT_COVARIANCE_UNKNOWN;
  pose.covariance.at(RobotData::COV_YAWYAW_INDEX) = t.real();

  geometry_msgs::PoseWithCovariance vel;
  vel.pose.position.x = t.real();
  vel.pose.position.y = t.real();
  vel.pose.position.z = t.real();
  vel.pose.orientation = quaternionFromYaw(t.real());
  vel.covariance.at(RobotData::COV_XX_INDEX) = t.real();
  vel.covariance.at(RobotData::COV_XY_INDEX) = t.real();
  vel.covariance.at(RobotData::COV_YX_INDEX) = t.real();
  vel.covariance.at(RobotData::COV_YY_INDEX) = t.real();
  vel.covariance.at(RobotData::COV_ZZ_INDEX) = ROBOT_COVARIANCE_UNKNOWN;
  vel.covariance.at(RobotData::COV_ROLLROLL_INDEX) = ROBOT_COVARIANCE_UNKNOWN;
  vel.covariance.at(RobotData::COV_PITCHPITCH_INDEX) = ROBOT_COVARIANCE_UNKNOWN;
  vel.covariance.at(RobotData::COV_YAWYAW_INDEX) = t.real();

  geometry_msgs::Pose goal;
  goal.position.x = t.real();
  goal.position.y = t.real();
  goal.orientation = quaternionFromYaw(t.real());

  const double obst_dist = t.real();
  const double exec_time = t.real();
  return RobotData(pose, vel, goal, obst_dist, exec_time);
}

// Field order follows PeopleLogger::personToString (25 values after the timestamp).
Person readPerson(Tokens& t) {
  const std::string name = t.word();
  const double reliability = t.real();

  geometry_msgs::PoseWithCovariance pose;
  pose.pose.position.x = t.real();
  pose.pose.position.y = t.real();
  pose.pose.position.z = t.real();
  pose.pose.orientation = quaternionFromYaw(t.real());
  pose.covariance.at(Person::COV_XX_INDEX) = t.real();
  pose.covariance.at(Person::COV_XY_INDEX) = t.real();
  pose.covariance.at(Person::COV_YX_INDEX) = t.real();
  pose.covariance.at(Person::COV_YY_INDEX) = t.real();
  pose.covariance.at(Person::COV_YAWYAW_INDEX) = t.real();

  geometry_msgs::PoseWithCovariance vel;
  vel.pose.position.x = t.real();
  vel.pose.position.y = t.real();
  vel.pose.position.z = t.real();
  vel.pose.orientation = quaternionFromYaw(t.real());
  vel.covariance.at(Person::COV_XX_INDEX) = t.real();
  vel.covariance.at(Person::COV_XY_INDEX) = t.real();
  vel.covariance.at(Person::COV_YX_INDEX) = t.real();
  vel.covariance.at(Person::COV_YY_INDEX) = t.real();
  vel.covariance.at(Person::COV_YAWYAW_INDEX) = t.real();

  const unsigned int detection_id = static_cast<unsigned int>(t.integer());
  const unsigned long int track_age = t.integer();
  const bool matched = t.integer() != 0;
  const bool occluded = t.integer() != 0;
  std::string group_name = t.word();
  if (group_name == "none") group_name = "";
  return Person(name, pose, vel, reliability, occluded, matched, detection_id, track_age, group_name);
}

struct Case {
  std::vector<std::pair<double, RobotData>> robot;
  std::vector<std::pair<double, Person>> people;
  std::vector<Component> components;
  Params params;
};

Case readCase(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("harness: cannot open " + path);
  Tokens t(in);
  Case c;
  while (!t.done()) {
    const std::string section = t.word();
    if (section == "ROBOT") {
      const unsigned long n = t.integer();
      for (unsigned long i = 0; i < n; ++i) {
        const double stamp = t.real();
        c.robot.emplace_back(stamp, readRobot(t));
      }
    } else if (section == "PEOPLE") {
      const unsigned long n = t.integer();
      for (unsigned long i = 0; i < n; ++i) {
        const double stamp = t.real();
        c.people.emplace_back(stamp, readPerson(t));
      }
    } else if (section == "PARAMS") {
      c.params.personal_space_threshold = t.real();
      c.params.goal_tolerance_xy = t.real();
      c.params.goal_tolerance_yaw = t.real();
    } else if (section == "COMPONENT") {
      const unsigned long n = t.integer();
      for (unsigned long i = 0; i < n; ++i) {
        Component k{};
        k.px = t.real(); k.py = t.real(); k.pyaw = t.real();
        k.cxx = t.real(); k.cxy = t.real(); k.cyx = t.real(); k.cyy = t.real();
        k.var_front = t.real(); k.var_rear = t.real(); k.var_side = t.real();
        k.rx = t.real(); k.ry = t.real();
        k.unify = t.integer() != 0;
        c.components.push_back(k);
      }
    } else {
      throw std::runtime_error("harness: unknown section " + section);
    }
  }
  return c;
}

void emit(const std::string& key, double value) {
  std::printf("@@ %s %.17g\n", key.c_str(), value);
  std::fflush(stdout);
}

void emitText(const std::string& key, const std::string& text) {
  std::printf("@@ %s %s\n", key.c_str(), text.c_str());
  std::fflush(stdout);
}

// Read-only view of GoalReached's protected flags (no upstream behaviour changed).
class GoalReachedProbe : public srpb::evaluation::GoalReached {
public:
  using srpb::evaluation::GoalReached::GoalReached;
  bool xyViolated() const { return tolerance_xy_violated_; }
  bool yawViolated() const { return tolerance_yaw_violated_; }
};

template <typename F>
void guarded(const std::string& key, F&& body) {
  try {
    body();
  } catch (const std::exception& exc) {
    emitText(key + ".exception", std::string(typeid(exc).name()) + " " + exc.what());
  }
}

void runPsi(const Case& c) {
  guarded("psi", [&]() {
    using srpb::evaluation::PersonalSpaceIntrusion;
    if (!c.people.empty()) {
      PersonalSpaceIntrusion psi(c.robot, c.people, c.params.personal_space_threshold);
      emit("psi.value", psi.getValue());
      emit("psi.value_min", psi.getValueMin());
      emit("psi.value_max", psi.getValueMax());
      emit("psi.violations", psi.getViolations());
      return;
    }
    // With empty people_data the upstream constructor returns before compute(), so
    // the result members are never initialised. Construct the object in storage
    // pre-filled with two different byte patterns to expose the indeterminacy.
    for (int pattern : {0x00, 0x7f}) {
      alignas(PersonalSpaceIntrusion) unsigned char storage[sizeof(PersonalSpaceIntrusion)];
      std::memset(storage, pattern, sizeof(storage));
      auto* psi = new (storage) PersonalSpaceIntrusion(c.robot, c.people, c.params.personal_space_threshold);
      const std::string prefix = "psi.uninitialised_fill_" + std::to_string(pattern);
      emit(prefix + ".value", psi->getValue());
      emit(prefix + ".value_min", psi->getValueMin());
      emit(prefix + ".value_max", psi->getValueMax());
      emit(prefix + ".violations", psi->getViolations());
      psi->~PersonalSpaceIntrusion();
    }
  });
}

void runPsiComponent(const Case& c) {
  for (size_t i = 0; i < c.components.size(); ++i) {
    const Component& k = c.components[i];
    const std::string key = "component." + std::to_string(i);
    guarded(key, [&]() {
      social_nav_utils::PersonalSpaceIntrusion psi(
        k.px, k.py, k.pyaw, k.cxx, k.cxy, k.cyx, k.cyy, k.var_front, k.var_rear, k.var_side, k.rx, k.ry, k.unify);
      emit(key + ".raw", psi.getScale());
      psi.normalize();
      emit(key + ".normalized", psi.getScale());
    });
  }
}

void runRobot(const Case& c, const std::string& mode) {
  using namespace srpb::evaluation;
  const bool all = mode == "robot_all";
  if (all || mode == "vsm") guarded("vsm", [&]() { emit("vsm.value", VelocitySmoothness(c.robot).getValue()); });
  if (all || mode == "hsm") guarded("hsm", [&]() { emit("hsm.value", HeadingChangeSmoothness(c.robot).getValue()); });
  if (all || mode == "chc") guarded("chc", [&]() { emit("chc.value", CumulativeHeadingChange(c.robot).getValue()); });
  if (all || mode == "plen") guarded("plen", [&]() { emit("plen.value", PathLinearLength(c.robot).getValue()); });
  if (all || mode == "mef") guarded("mef", [&]() { emit("mef.value", MotionEfficiency(c.robot).getValue()); });
  if (all || mode == "goal") guarded("goal", [&]() {
    GoalReachedProbe goal(c.robot, c.params.goal_tolerance_xy, c.params.goal_tolerance_yaw);
    emit("goal.value", goal.getValue());
    emit("goal.xy_violated", goal.xyViolated() ? 1.0 : 0.0);
    emit("goal.yaw_violated", goal.yawViolated() ? 1.0 : 0.0);
  });
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <case_file> <mode>\n", argv[0]);
    return 2;
  }
  const std::string mode = argv[2];
  try {
    const Case c = readCase(argv[1]);
    emit("harness.robot_samples", static_cast<double>(c.robot.size()));
    emit("harness.people_samples", static_cast<double>(c.people.size()));
    if (mode == "psi") {
      runPsi(c);
    } else if (mode == "psi_component") {
      runPsiComponent(c);
    } else if (mode == "vsm" || mode == "hsm" || mode == "chc" || mode == "plen" || mode == "mef" ||
               mode == "goal" || mode == "robot_all") {
      runRobot(c, mode);
    } else {
      std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
      return 2;
    }
  } catch (const std::exception& exc) {
    std::fprintf(stderr, "harness error: %s\n", exc.what());
    return 3;
  }
  emitText("harness.done", "1");
  return 0;
}
