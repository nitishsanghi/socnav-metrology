// Stand-in for tf2/LinearMath/Transform.h. tf2::Transform is only named by the
// never-called Person::transform / Group::transform bodies, so it is an opaque type.
#pragma once

namespace tf2 {
class Transform {};
}  // namespace tf2
