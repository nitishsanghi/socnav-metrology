#!/usr/bin/env bash
# Build the dev-only SRPB harness against pinned, unmodified upstream sources.
#
# Usage:
#   dev/upstream_harness/srpb/build_harness.sh <upstream-candidates-root> [config ...]
#
# <upstream-candidates-root> must contain srpb/, social_nav_utils/ and
# people_msgs_utils/ checked out at the commits pinned in upstream_sources.sha256;
# every upstream file that is compiled or included is hash-checked first.
#
# Per-package flags reproduce the pinned CMakeLists.txt files:
#   social_nav_utils, people_msgs_utils : add_definitions(-std=c++17), no build type -> -O0
#   srpb_evaluation (+ this harness, which stands in for src/main.cpp):
#                                         SET(CMAKE_BUILD_TYPE Release) -> -O3 -DNDEBUG -std=c++17
#
# Configurations (default: host-gcc13 gcc12):
#   host-gcc13                 host g++ 13, upstream flags (robot-only metrics; PSI traps, see NOTES.md)
#   host-gcc13-angles-legacy   as host-gcc13 with the legacy ROS angles::normalize_angle variant
#   gcc12                      g++ 12.2 from the local Docker image $SRPB_GCC12_IMAGE (default
#                              a local Debian g++ 12.2.0 image), upstream flags; used for PSI (see NOTES.md)
#   gcc12-angles-legacy        as gcc12 with the legacy angles variant
#   host-gcc13-noreach-traps   diagnostic: social_nav_utils at -O0 -fno-unreachable-traps
#   host-gcc13-snu-O3          diagnostic: social_nav_utils and people_msgs_utils at -O3 -DNDEBUG
#   gcc12-snu-O3               diagnostic: same with g++ 12
#   host-gcc13-ubsan           diagnostic: all packages -O0 -fsanitize=undefined,address
#
# CPU policy: every compiler process runs under `taskset -c 0-11 nice`, at most two at a time.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 1 ]]; then
  echo "usage: $0 <upstream-candidates-root> [config ...]" >&2
  exit 2
fi
UPSTREAM="$(cd "$1" && pwd)"
shift
CONFIGS=("$@")
if [[ ${#CONFIGS[@]} -eq 0 ]]; then
  CONFIGS=(host-gcc13 gcc12)
fi
IMAGE="${SRPB_GCC12_IMAGE:?set SRPB_GCC12_IMAGE to a Docker image that provides Debian g++ 12.2.0 (for example gcc:12)}"
export OMP_NUM_THREADS=1

(cd "$UPSTREAM" && sha256sum --quiet -c "$HERE/upstream_sources.sha256")
echo "upstream sources: all hashes match upstream_sources.sha256"

SNU_SOURCES=(social_nav_utils/src/gaussians.cpp social_nav_utils/src/personal_space_intrusion.cpp
             social_nav_utils/src/ellipse_fitting.cpp)
PMU_SOURCES=(people_msgs_utils/src/person.cpp people_msgs_utils/src/group.cpp people_msgs_utils/src/utils.cpp)
SRPB_SOURCES=(srpb/srpb_evaluation/src/metric_gaussian.cpp srpb/srpb_evaluation/src/rewinder.cpp)

# build_one <config> <cxx> <upstream-root> <harness-dir> <out-dir> <angles-define> <snu-flags> <srpb-flags> <link-flags>
build_one() {
  local config="$1" cxx="$2" up="$3" hd="$4" out="$5" angles="$6" snu_flags="$7" srpb_flags="$8" link_flags="$9"
  local inc="-I$hd/ros_standins -I$up/srpb/srpb_evaluation/include -I$up/srpb/srpb_logger/include"
  inc="$inc -I$up/social_nav_utils/include -I$up/people_msgs_utils/include"
  mkdir -p "$out/obj"
  local jobs=()
  local src
  for src in "${SNU_SOURCES[@]}" "${PMU_SOURCES[@]}"; do
    jobs+=("$cxx -std=c++17 $snu_flags $angles $inc -c $up/$src -o $out/obj/$(echo "$src" | tr '/' '_' | sed 's/\.cpp$/.o/')")
  done
  for src in "${SRPB_SOURCES[@]}"; do
    jobs+=("$cxx -std=c++17 $srpb_flags $angles $inc -c $up/$src -o $out/obj/$(echo "$src" | tr '/' '_' | sed 's/\.cpp$/.o/')")
  done
  jobs+=("$cxx -std=c++17 $srpb_flags $angles $inc -c $hd/srpb_harness.cpp -o $out/obj/srpb_harness.o")
  printf '%s\n' "${jobs[@]}" > "$out/compile_commands.txt"
  printf '%s\0' "${jobs[@]}" | xargs -0 -P 2 -I{} sh -c 'taskset -c 0-11 nice {} 2>>"$0/compiler_warnings.txt"' "$out"
  taskset -c 0-11 nice $cxx $link_flags "$out"/obj/*.o -o "$out/srpb_harness" -lm
  # Evidence: machine code of the return-less social_nav_utils overload on the PSI path
  # (gaussians.cpp:66-68), then drop the objects to keep the build tree small.
  objdump -d -C --no-show-raw-insn "$out/obj/social_nav_utils_src_gaussians.o" > "$out/obj/gaussians.dis"
  awk '/<social_nav_utils::calculateGaussian\(social_nav_utils::Vector2<double> const&, social_nav_utils::Vector2<double> const&, social_nav_utils::Matrix2<double> const&\)>:/{p=1} p{print} p&&/^$/{exit}' \
    "$out/obj/gaussians.dis" > "$out/disassembly_calculateGaussian_Vector2d.txt"
  awk '/<double social_nav_utils::calculateGaussian<social_nav_utils::Vector2<double>, social_nav_utils::Matrix2<double> >\(/{p=1} p{print} p&&/^$/{exit}' \
    "$out/obj/gaussians.dis" > "$out/disassembly_calculateGaussian_template.txt"
  rm -rf "$out/obj"
  {
    echo "config=$config"
    echo "compiler=$($cxx --version | head -1)"
    echo "social_nav_utils_and_people_msgs_utils_flags=-std=c++17 $snu_flags $angles"
    echo "srpb_evaluation_and_harness_flags=-std=c++17 $srpb_flags $angles"
    echo "link_flags=$link_flags"
  } > "$out/build-info.txt"
  echo "built $out/srpb_harness ($config)"
}

for config in "${CONFIGS[@]}"; do
  out="$HERE/build/$config"
  rm -rf "$out"
  mkdir -p "$out"
  angles=""
  [[ "$config" == *angles-legacy ]] && angles="-DSRPB_STANDIN_ANGLES_LEGACY"
  case "$config" in
    host-gcc13|host-gcc13-angles-legacy)
      build_one "$config" g++-13 "$UPSTREAM" "$HERE" "$out" "$angles" "" "-O3 -DNDEBUG" "" ;;
    host-gcc13-noreach-traps)
      build_one "$config" g++-13 "$UPSTREAM" "$HERE" "$out" "" "-O0 -fno-unreachable-traps" "-O3 -DNDEBUG" "" ;;
    host-gcc13-snu-O3)
      build_one "$config" g++-13 "$UPSTREAM" "$HERE" "$out" "" "-O3 -DNDEBUG" "-O3 -DNDEBUG" "" ;;
    host-gcc13-ubsan)
      build_one "$config" g++-13 "$UPSTREAM" "$HERE" "$out" "" "-O0 -g -fsanitize=undefined,address" \
        "-O0 -g -fsanitize=undefined,address" "-fsanitize=undefined,address" ;;
    gcc12|gcc12-angles-legacy|gcc12-snu-O3)
      snu=""
      [[ "$config" == gcc12-snu-O3 ]] && snu="-O3 -DNDEBUG"
      # Compile inside the image (sources mounted read-only); the binary links libstdc++
      # statically and runs on the host, so libm is the host glibc used by the Python port.
      chmod 777 "$out"
      docker run --rm --network none --cpuset-cpus=0-1 --user "$(id -u):$(id -g)" \
        -v "$UPSTREAM:/upstream:ro" -v "$HERE:/harness:ro" -v "$out:/out" \
        -v /usr/include/eigen3:/usr/include/eigen3:ro -v /usr/include/boost:/usr/include/boost:ro \
        --entrypoint /bin/bash "$IMAGE" -c "
          set -euo pipefail
          export OMP_NUM_THREADS=1
          $(declare -f build_one)
          SNU_SOURCES=(${SNU_SOURCES[*]}); PMU_SOURCES=(${PMU_SOURCES[*]}); SRPB_SOURCES=(${SRPB_SOURCES[*]})
          build_one '$config' g++-12 /upstream /harness /out '$angles' '$snu' '-O3 -DNDEBUG' '-static-libstdc++ -static-libgcc'
        "
      echo "image=$IMAGE ($(docker image inspect --format '{{.Id}}' "$IMAGE"))" >> "$out/build-info.txt"
      ;;
    *)
      echo "unknown config $config" >&2
      exit 2 ;;
  esac
done
