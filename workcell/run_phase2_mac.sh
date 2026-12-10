#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 ]]; then
  echo "Usage: bash run_phase2_mac.sh /path/to/private-checkout phase2_check.py [arguments...]" >&2
  exit 2
fi
sim_dir="$(cd "$(dirname "$0")" && pwd)"
checkout="$(cd "$1" && pwd)"
shift
interface="$checkout/ros2/garbage_sorting_interfaces"
if [[ ! -f "$interface/msg/RGBDFrame.msg" ]]; then
  echo "The checkout must contain the phase-II ROS interfaces." >&2
  exit 2
fi
export PHASE2_SIM_DIR="$sim_dir"
export PHASE2_CHECKOUT="$checkout"
export PHASE2_ENV_DIR="${PHASE2_ENV_DIR:-$sim_dir/ros_env}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-89}"
export ROS_LOCALHOST_ONLY=1
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_LOG_DIR="$PHASE2_ENV_DIR/log"
pixi_bin="${PIXI_BIN:-pixi}"
if [[ -z "${PIXI_BIN:-}" && -x "$sim_dir/ros_env/bin/pixi" ]]; then
  pixi_bin="$sim_dir/ros_env/bin/pixi"
fi
exec "$pixi_bin" run --locked --manifest-path "$PHASE2_ENV_DIR/pixi.toml" bash -c '
  set -e
  cd "$PHASE2_SIM_DIR"
  build_dir="$PHASE2_ENV_DIR/build"
  install_dir="$PHASE2_ENV_DIR/install"
  prefix="$(python -c "import sys; print(sys.prefix)")"
  stamp="$install_dir/.interface-inputs"
  if [[ -z "${PHASE2_INTERFACE_KEY:-}" || ! -f "$install_dir/local_setup.bash" || ! -f "$stamp" || "$(cat "$stamp")" != "$PHASE2_INTERFACE_KEY" ]]; then
    colcon --log-base "$PHASE2_ENV_DIR/build-log" build \
    --base-paths "$PHASE2_CHECKOUT/ros2/garbage_sorting_interfaces" \
    --build-base "$build_dir" --install-base "$install_dir" \
    --cmake-args -DBUILD_TESTING=OFF "-DPython3_EXECUTABLE=$prefix/bin/python" \
    "-DCMAKE_SHARED_LINKER_FLAGS=-L\"$prefix/lib\"" "-DCMAKE_MODULE_LINKER_FLAGS=-L\"$prefix/lib\"" \
    "-DCMAKE_EXE_LINKER_FLAGS=-L\"$prefix/lib\""
    if [[ -n "${PHASE2_INTERFACE_KEY:-}" ]]; then
      echo "$PHASE2_INTERFACE_KEY" > "$stamp"
    fi
  fi
  source "$install_dir/local_setup.bash"
  export PYTHONPATH="${PHASE2_SOURCE_DIR:-$PHASE2_CHECKOUT/src}:${PYTHONPATH:-}"
  exec python "$@"
' phase2 "$@"
